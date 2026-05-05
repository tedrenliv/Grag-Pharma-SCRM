"""
Cascade Impact (CI) Skill — τ = CI.
Sixth decision-type Skill: given local impact assessments at upstream nodes,
what is the propagated impact at the risk-factor anchor node v?

Templates T_CI-1 through T_CI-4 fire against edge attributes to produce μ_att.
Cascade propagation (Eq. 4-5) is then executed by dempster_shafer.propagation.
"""
from __future__ import annotations
import networkx as nx
from dataclasses import dataclass, field

from skills.base import Skill, SkillBenchmark
from fuzzy.mamdani import InferenceTemplate
from dempster_shafer.bpa import BPA
from dempster_shafer.propagation import cascade_propagate, PropagationTrace
from fuzzy.fuzzification import (
    fuzzify_buffer_inventory, fuzzify_substitutability,
    fuzzify_regulatory_approval, edge_criticality_class,
)
from config import CASCADE_DEPTH_BUDGET, CASCADE_CONVERGENCE_EPS


def build_ci_skill() -> Skill:
    """
    Construct S_CI = (τ=CI, P_CI, F_CI, T_CI, B_CI) with initial template weights
    from the paper (§3.4).
    """
    templates = [
        # T_CI-1 (w=0.85): IF upstream_IA ∈ {H,VH} AND edge_criticality ∈ {H,VH}
        #                   AND substitutability ∈ {L,VL}
        #                   THEN propagated_IA ∈ {H,VH}  → μ_att HIGH (propagate fully)
        InferenceTemplate(
            template_id="T_CI-1",
            antecedents={
                "upstream_ia_label": {"H", "VH"},
                "edge_criticality": {"H", "VH"},
                "substitutability": {"L", "VL"},
            },
            consequent_label="H",   # high μ_att → pass impact through
            weight=0.85,
        ),
        # T_CI-2 (w=0.70): IF upstream_IA ∈ {H,VH} AND buffer_inventory ∈ {M,H}
        #                   AND lead_time_slack ∈ {M,H}
        #                   THEN propagated_IA = attenuated (μ_att LOW)
        InferenceTemplate(
            template_id="T_CI-2",
            antecedents={
                "upstream_ia_label": {"H", "VH"},
                "buffer_inventory": {"M", "H"},
                "lead_time_slack": {"M", "H"},
            },
            consequent_label="L",   # low μ_att → attenuate toward Θ
            weight=0.70,
        ),
        # T_CI-3 (w=0.80): IF regulatory_approval_required AND alt_supplier_approved=FALSE
        #                   THEN substitutability = VL  (constrains substitution options)
        InferenceTemplate(
            template_id="T_CI-3",
            antecedents={
                "regulatory_required": {"True"},
                "alt_supplier_approved": {"False"},
            },
            consequent_label="VH",  # very high μ_att (constraint propagates)
            weight=0.80,
        ),
        # T_CI-4 (w=0.65): IF propagation_depth >= 3 AND evidence_corroboration ∈ {L,VL}
        #                   THEN emit high ignorance mass on Θ (μ_att → 0)
        InferenceTemplate(
            template_id="T_CI-4",
            antecedents={
                "deep_propagation": {"True"},
                "evidence_corroboration": {"L", "VL"},
            },
            consequent_label="VL",  # very low μ_att → push to ignorance
            weight=0.65,
        ),
    ]

    patterns = {
        ("api_supply",          "H"):  {"mu_att_base": 0.85},
        ("api_supply",          "VH"): {"mu_att_base": 0.92},
        ("cold_chain",          "H"):  {"mu_att_base": 0.80},
        ("regulated_wholesaler","M"):  {"mu_att_base": 0.60},
        ("regulated_wholesaler","H"):  {"mu_att_base": 0.75},
        ("repackaging",         "M"):  {"mu_att_base": 0.50},
    }

    fuzzification = {
        "buffer_inventory_scale": ("L", "M", "H"),
        "substitutability_scale": ("VL", "L", "M", "H", "VH"),
        "lead_time_threshold_days": 7,
    }

    return Skill(
        tau="CI",
        patterns=patterns,
        fuzzification=fuzzification,
        templates=templates,
        benchmark=SkillBenchmark(
            gamma=0.314, delta=0.1485, version="1.0",
        ),
    )


@dataclass
class CISkillEvaluator:
    """
    Wraps the CI Skill and orchestrates cascade propagation.
    Given local IA BPAs at each upstream node, computes propagated m_IA(anchor).
    """
    skill: Skill = field(default_factory=build_ci_skill)

    def compute_mu_att(
        self,
        upstream_node: str,
        downstream_node: str,
        edge_attrs: dict,
        upstream_ia_label: str,
        propagation_depth: int,
        evidence_corroboration: str = "M",
    ) -> float:
        """
        Fire T_CI templates against edge attributes to get μ_att ∈ [0,1].
        μ_att = 1 → no attenuation (full propagation)
        μ_att = 0 → full attenuation (all mass to Θ)
        """
        kappa = fuzzify_substitutability(edge_attrs.get("kappa", "M"))
        b = fuzzify_buffer_inventory(edge_attrs.get("b", "M"))
        r = fuzzify_regulatory_approval(edge_attrs.get("r", False))
        crit = edge_criticality_class(edge_attrs)

        # Lead-time slack (days available vs threshold)
        lead_time = float(edge_attrs.get("lead_time_days", 14))
        slack_label = "H" if lead_time >= 21 else ("M" if lead_time >= 7 else "L")

        inputs = {
            "upstream_ia_label": upstream_ia_label,
            "edge_criticality": crit,
            "substitutability": kappa,
            "buffer_inventory": b,
            "lead_time_slack": slack_label,
            "regulatory_required": str(r),
            "alt_supplier_approved": str(not r),  # proxy: reg_required → alt not approved
            "deep_propagation": str(propagation_depth >= 3),
            "evidence_corroboration": evidence_corroboration,
        }

        result = self.skill.infer(inputs)
        # Map consequent label to μ_att value
        label_to_mu = {"VL": 0.10, "L": 0.30, "M": 0.55, "H": 0.80, "VH": 0.95}
        mu_att = label_to_mu.get(result["label"], 0.50)

        return mu_att

    def evaluate(
        self,
        anchor_node: str,
        G: nx.DiGraph,
        local_ia_bpas: dict[str, BPA],
        depth_budget: int = CASCADE_DEPTH_BUDGET,
    ) -> tuple[BPA, PropagationTrace]:
        """
        Full cascade evaluation at anchor_node.
        Returns (propagated_BPA, PropagationTrace) for audit.
        """
        depth_counter: dict[str, int] = {}

        def mu_att_fn(u: str, v: str, edge_data: dict) -> float:
            upstream_bpa = local_ia_bpas.get(u, BPA.vacuous())
            upstream_label = upstream_bpa.most_likely_label()
            depth = depth_counter.get(u, 0)
            return self.compute_mu_att(u, v, edge_data, upstream_label, depth)

        return cascade_propagate(
            anchor_node=anchor_node,
            G=G,
            local_ia_bpas=local_ia_bpas,
            mu_att_fn=mu_att_fn,
            depth_budget=depth_budget,
            eps=CASCADE_CONVERGENCE_EPS,
        )
