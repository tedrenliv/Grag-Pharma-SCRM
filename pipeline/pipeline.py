"""
Full 6-layer G-RAG pipeline.
Supports variants V0 (flat+IA), V1 (G-RAG+IA), V2 (flat+CI), V3 (G-RAG+CI).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date
import networkx as nx

from config import VARIANT_CONFIG, TOP_K, BETA_DEFAULT, OMEGA_DEFAULT
from data.risk_factors import RiskFactor
from retrieval.vector_store import VectorStore
from retrieval.grag_retriever import GRAGRetriever, ScoredChunk
from pipeline.query_formulator import SkillAwareQueryFormulator, QuerySpec
from pipeline.llm_extractor import GroundedLLMExtractor, ExtractionResult
from pipeline.skill_router import SkillRouter
from skills.skill_repository import SkillRepository
from skills.ci_skill import CISkillEvaluator
from dempster_shafer.bpa import BPA
from dempster_shafer.combination import ds_combine_sequence
from dempster_shafer.propagation import PropagationTrace


@dataclass
class SkillAssessment:
    skill_type: str
    query_spec: QuerySpec
    retrieved_chunks: list[ScoredChunk]
    extraction: ExtractionResult
    inference_result: dict
    bpa: BPA
    propagation_trace: PropagationTrace | None = None


@dataclass
class RiskAssessmentResult:
    """Layer-6 output: risk profile, rankings, Skill Trace."""
    risk_factor: RiskFactor
    variant: str
    anchor_node: str
    skill_assessments: list[SkillAssessment] = field(default_factory=list)
    combined_bpa: BPA = field(default_factory=BPA.vacuous)
    final_label: str = "M"
    final_crisp: float = 0.5
    risk_priority: str = "M"
    skill_trace: dict = field(default_factory=dict)
    cascade_path: dict = field(default_factory=dict)

    def build_skill_trace(self) -> dict:
        trace = {
            "variant": self.variant,
            "risk_factor": self.risk_factor.name,
            "anchor_node": self.anchor_node,
            "final_label": self.final_label,
            "final_crisp": self.final_crisp,
            "combined_bpa": self.combined_bpa.to_dict(),
            "belief_plausibility_width": self.combined_bpa.interval_width(),
            "skills": [],
        }
        for sa in self.skill_assessments:
            skill_entry = {
                "skill_type": sa.skill_type,
                "query": sa.query_spec.query_text[:200],
                "n_chunks_retrieved": len(sa.retrieved_chunks),
                "extraction_status": sa.extraction.status,
                "n_facts_extracted": len(sa.extraction.extracted_facts),
                "inference_result": sa.inference_result,
                "bpa": sa.bpa.to_dict(),
            }
            if sa.propagation_trace:
                skill_entry["cascade"] = {
                    "depth_reached": sa.propagation_trace.depth_reached,
                    "n_edges_fired": len(sa.propagation_trace.edge_firings),
                    "edge_firings": sa.propagation_trace.edge_firings[:10],
                }
            trace["skills"].append(skill_entry)
        return trace


class GRAGPipeline:
    """
    Six-layer pipeline:
    L1: Document ingestion (pre-built VectorStore)
    L2: G-RAG or flat retrieval
    L3: Skill-routed evidence extraction
    L4: Skill inference (Mamdani fuzzy)
    L5: Dempster-Shafer aggregation
    L6: Risk profile output
    """

    def __init__(
        self,
        vector_store: VectorStore,
        G: nx.DiGraph,
        variant: str = "V3",
        evaluation_date: date | None = None,
        beta: float = BETA_DEFAULT,
        omega: float = OMEGA_DEFAULT,
    ):
        assert variant in VARIANT_CONFIG, f"Unknown variant: {variant}"
        self.variant = variant
        self.config = VARIANT_CONFIG[variant]
        self.G = G

        # Layer 2: retriever
        if self.config["grag"]:
            self.retriever = GRAGRetriever.grag_retriever(
                vector_store, G, beta=beta, omega=omega
            )
        else:
            self.retriever = GRAGRetriever.flat_retriever(vector_store, G)

        # Layer 3
        self.query_formulator = SkillAwareQueryFormulator()
        self.extractor = GroundedLLMExtractor()
        self.skill_router = SkillRouter(G, enable_ci_skill=self.config["ci_skill"])

        # Layer 4
        self.skill_repo = SkillRepository()
        self.ci_evaluator = CISkillEvaluator() if self.config["ci_skill"] else None

    def run(
        self,
        risk_factor: RiskFactor,
        anchor_node: str | None = None,
        sub_context: str = "Both",
        k: int = TOP_K,
    ) -> RiskAssessmentResult:
        """
        Full pipeline run for one risk factor.
        Returns RiskAssessmentResult with Skill Trace populated.
        """
        # Select anchor node
        if anchor_node is None:
            anchor_node = risk_factor.anchor_nodes[0] if risk_factor.anchor_nodes else ""

        anchor_tier = self.G.nodes[anchor_node].get("tier", 0) if anchor_node in self.G else 0

        # Layer 3: determine which skills to invoke
        skill_types = self.skill_router.route(risk_factor)

        # Layer 4 & 5: run each skill
        assessments: list[SkillAssessment] = []
        local_ia_bpas: dict[str, BPA] = {}

        for skill_type in skill_types:
            if skill_type == "CI":
                assessment = self._run_ci_skill(
                    risk_factor, anchor_node, anchor_tier, local_ia_bpas, k, sub_context
                )
            else:
                assessment = self._run_standard_skill(
                    risk_factor, skill_type, anchor_node, anchor_tier, k, sub_context
                )
                if skill_type == "IA":
                    local_ia_bpas[anchor_node] = assessment.bpa

            assessments.append(assessment)

        # Layer 5: DS aggregation across Skills
        skill_bpas = [sa.bpa for sa in assessments if sa.bpa]
        try:
            combined = ds_combine_sequence(skill_bpas) if len(skill_bpas) > 1 else (
                skill_bpas[0] if skill_bpas else BPA.vacuous()
            )
        except ValueError:
            combined = skill_bpas[-1] if skill_bpas else BPA.vacuous()

        final_label = combined.most_likely_label()
        final_crisp = combined.defuzzify()

        # RP: risk priority from LA + IA combination
        la_bpa = next((sa.bpa for sa in assessments if sa.skill_type == "LA"), BPA.vacuous())
        ia_bpa = next((sa.bpa for sa in assessments if sa.skill_type in ("IA", "CI")), BPA.vacuous())
        rp_inputs = {
            "likelihood": la_bpa.most_likely_label(),
            "impact": ia_bpa.most_likely_label(),
        }
        rp_result = self.skill_repo.get("RP").infer(rp_inputs)

        result = RiskAssessmentResult(
            risk_factor=risk_factor,
            variant=self.variant,
            anchor_node=anchor_node,
            skill_assessments=assessments,
            combined_bpa=combined,
            final_label=final_label,
            final_crisp=final_crisp,
            risk_priority=rp_result["label"],
        )
        result.skill_trace = result.build_skill_trace()
        return result

    def _run_standard_skill(
        self,
        risk_factor: RiskFactor,
        skill_type: str,
        anchor_node: str,
        anchor_tier: int,
        k: int,
        sub_context: str,
    ) -> SkillAssessment:
        # L2: formulate query and retrieve
        query_spec = self.query_formulator.formulate(
            risk_factor.name, skill_type, anchor_node, anchor_tier,
            G=self.G if self.config["grag"] else None,
            enable_grag=self.config["grag"],
            sub_context=sub_context,
        )
        chunks = self.retriever.retrieve(query_spec.query_text, anchor_node, k=k)

        # L3: extract evidence
        decision_q = self.skill_router.get_decision_question(skill_type, risk_factor.name, anchor_node)
        extraction = self.extractor.extract(decision_q, chunks)
        bpa = extraction.to_bpa()

        # L4: Mamdani inference using extracted linguistic assessment
        label = bpa.most_likely_label()
        inference_inputs = self._build_inference_inputs(skill_type, label, extraction)
        skill = self.skill_repo.get(skill_type)
        inference_result = skill.infer(inference_inputs)

        # Override BPA with inference result if stronger
        inferred_bpa = BPA.from_label(inference_result["label"], certainty=0.70)
        try:
            from dempster_shafer.combination import dempster_combine
            combined_bpa = dempster_combine(bpa, inferred_bpa)
        except ValueError:
            combined_bpa = bpa

        return SkillAssessment(
            skill_type=skill_type,
            query_spec=query_spec,
            retrieved_chunks=chunks,
            extraction=extraction,
            inference_result=inference_result,
            bpa=combined_bpa,
        )

    def _run_ci_skill(
        self,
        risk_factor: RiskFactor,
        anchor_node: str,
        anchor_tier: int,
        local_ia_bpas: dict[str, BPA],
        k: int,
        sub_context: str,
    ) -> SkillAssessment:
        # Retrieve cascade-focused evidence
        inbound_edges = [(u, anchor_node, self.G.edges[u, anchor_node])
                         for u in self.G.predecessors(anchor_node)]
        query_spec = self.query_formulator.formulate_ci_query(
            risk_factor.name, anchor_node, anchor_tier, self.G, inbound_edges
        )
        chunks = self.retriever.retrieve(query_spec.query_text, anchor_node, k=k)

        decision_q = self.skill_router.get_decision_question("CI", risk_factor.name, anchor_node)
        extraction = self.extractor.extract(decision_q, chunks)

        # Populate local_ia_bpas for upstream nodes using vacuous if not assessed
        all_upstream = list(self.G.predecessors(anchor_node))
        for up_node in all_upstream:
            if up_node not in local_ia_bpas:
                local_ia_bpas[up_node] = BPA.from_label("M", certainty=0.50)

        # L4: CI Skill cascade propagation
        propagated_bpa, prop_trace = self.ci_evaluator.evaluate(
            anchor_node=anchor_node,
            G=self.G,
            local_ia_bpas=local_ia_bpas,
        )

        inference_result = {
            "label": propagated_bpa.most_likely_label(),
            "defuzzified": propagated_bpa.defuzzify(),
            "propagation_depth": prop_trace.depth_reached,
            "n_edges_fired": len(prop_trace.edge_firings),
        }

        return SkillAssessment(
            skill_type="CI",
            query_spec=query_spec,
            retrieved_chunks=chunks,
            extraction=extraction,
            inference_result=inference_result,
            bpa=propagated_bpa,
            propagation_trace=prop_trace,
        )

    def _build_inference_inputs(
        self,
        skill_type: str,
        primary_label: str,
        extraction: ExtractionResult,
    ) -> dict:
        """Map extraction output to Mamdani engine input variables."""
        base = {"primary_label": primary_label}
        if skill_type == "LA":
            return {
                "incident_frequency": primary_label,
                "trend": primary_label,
                "lead_time": "M",
            }
        elif skill_type == "IA":
            return {
                "severity_precedent": primary_label,
                "scope": primary_label,
                "patient_safety": primary_label if primary_label in ("H", "VH") else "M",
            }
        elif skill_type == "VA":
            return {
                "buffer_stock": "L" if primary_label in ("H", "VH") else "M",
                "second_source": "L" if primary_label in ("H", "VH") else "M",
                "regulatory_gap": primary_label,
            }
        elif skill_type == "ME":
            return {
                "strategy_precedent": primary_label,
                "cost": "M",
                "implementation_lag": "M",
            }
        return base
