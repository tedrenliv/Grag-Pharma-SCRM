"""
Grounded LLM Extraction (Layer 2, final stage).
Implements the extraction prompt from Supplementary B.2.
Uses the Anthropic Claude API with citation and belief-mass extraction.
"""
from __future__ import annotations
import json
import re
from dataclasses import dataclass, field
from retrieval.grag_retriever import ScoredChunk
from config import LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, FRAME


EXTRACTION_SYSTEM_PROMPT = """You are an evidence extraction engine for pharmaceutical supply chain risk assessment.
You ONLY use information from the provided context blocks.
Do NOT use parametric/general knowledge.
If the context does not contain the answer, output {"status": "insufficient_evidence"}.
You must cite source_chunk_id for every extracted fact."""

EXTRACTION_TEMPLATE = """TASK: Extract structured evidence relevant to the following question:
"{decision_question}"

CONTEXT:
{context_blocks}

OUTPUT FORMAT (JSON only, no other text):
{{
  "extracted_facts": [
    {{
      "fact": "...",
      "linguistic_assessment": "VL|L|M|H|VH",
      "source_chunk_id": "...",
      "source_node_attribution": "...",
      "evidence_strength": "low|medium|high"
    }}
  ],
  "belief_mass_pre": {{
    "VL": 0.0, "L": 0.0, "M": 0.0, "H": 0.0, "VH": 0.0, "Theta": 0.0
  }},
  "status": "ok|insufficient_evidence|conflict"
}}

CONSTRAINTS:
- Every fact must cite a source_chunk_id present in CONTEXT.
- Belief masses must sum to 1.0.
- If status = "conflict", populate belief_mass_pre showing divergent assessments."""

CASCADE_TEMPLATE = """SYSTEM: You evaluate cascade-impact inference templates. You do NOT make risk decisions.

For the edge from upstream node "{u}" to downstream node "{v}":
- upstream IA mass function: {m_ia_u}
- edge attributes: {edge_attributes}
- evidence about this edge (retrieved): {edge_evidence}

Evaluate the firing strength μ_att ∈ [0,1] of edge attenuation per the templates:
T_CI-1: high impact + high criticality + low substitutability → no attenuation (μ_att → 1)
T_CI-2: high impact + buffered + slack lead-time → attenuation toward Theta (μ_att → 0)
T_CI-3: regulatory required + alt not approved → substitutability VL (μ_att → 1)
T_CI-4: depth >= 3 + corroboration low → high ignorance mass (μ_att → 0)

OUTPUT (JSON only):
{{
  "fired_templates": [{{"template_id": "...", "firing_strength": 0.0, "rationale": "..."}}],
  "edge_attenuation_mu_att": 0.0,
  "evidence_corroboration": "low|medium|high",
  "diagnostic_notes": "..."
}}"""


@dataclass
class ExtractionResult:
    extracted_facts: list[dict] = field(default_factory=list)
    belief_mass_pre: dict[str, float] = field(default_factory=dict)
    status: str = "ok"
    raw_response: str = ""

    def to_bpa(self):
        from dempster_shafer.bpa import BPA
        return BPA.from_dict(self.belief_mass_pre)


class GroundedLLMExtractor:
    """
    Calls the Claude API to extract structured evidence from retrieved chunks.
    Prompt structure is identical across V0–V3 (only context differs).
    """

    def __init__(self, model: str = LLM_MODEL):
        self.model = model
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def _format_context(self, scored_chunks: list[ScoredChunk]) -> str:
        blocks = []
        for i, sc in enumerate(scored_chunks):
            c = sc.chunk
            blocks.append(
                f"[CHUNK {i+1}] id={c.chunk_id} | source_node={c.source_node or '⊥'} "
                f"| doc_type={c.doc_type} | date={c.publication_date}\n"
                f"score=(sem={sc.semantic_score:.3f}, prox={sc.proximity_score:.3f}, "
                f"fresh={sc.freshness_score:.3f}, composite={sc.composite_score:.3f})\n"
                f"TEXT: {c.text}\n"
            )
        return "\n---\n".join(blocks)

    def extract(
        self,
        decision_question: str,
        scored_chunks: list[ScoredChunk],
    ) -> ExtractionResult:
        """Run grounded extraction. Returns ExtractionResult with BPA-ready masses."""
        context = self._format_context(scored_chunks)
        prompt = EXTRACTION_TEMPLATE.format(
            decision_question=decision_question,
            context_blocks=context,
        )
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=LLM_MAX_TOKENS,
                temperature=LLM_TEMPERATURE,
                system=EXTRACTION_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.content[0].text.strip()
            return self._parse_response(raw)
        except Exception as e:
            return ExtractionResult(
                status="error",
                raw_response=str(e),
                belief_mass_pre={"Theta": 1.0},
            )

    def _parse_response(self, raw: str) -> ExtractionResult:
        # Extract JSON from response
        json_match = re.search(r'\{.*\}', raw, re.DOTALL)
        if not json_match:
            return ExtractionResult(status="parse_error", raw_response=raw,
                                    belief_mass_pre={"Theta": 1.0})
        try:
            data = json.loads(json_match.group())
        except json.JSONDecodeError:
            return ExtractionResult(status="parse_error", raw_response=raw,
                                    belief_mass_pre={"Theta": 1.0})

        bm = data.get("belief_mass_pre", {"Theta": 1.0})
        # Normalise
        total = sum(bm.values())
        if total > 1e-9:
            bm = {k: v / total for k, v in bm.items()}
        else:
            bm = {"Theta": 1.0}

        return ExtractionResult(
            extracted_facts=data.get("extracted_facts", []),
            belief_mass_pre=bm,
            status=data.get("status", "ok"),
            raw_response=raw,
        )

    def evaluate_cascade_template(
        self,
        u: str,
        v: str,
        m_ia_u: dict,
        edge_attributes: dict,
        edge_evidence: str,
    ) -> dict:
        """Evaluate CI Skill template firing for one edge (Supplementary B.3)."""
        prompt = CASCADE_TEMPLATE.format(
            u=u, v=v,
            m_ia_u=json.dumps(m_ia_u),
            edge_attributes=json.dumps(edge_attributes),
            edge_evidence=edge_evidence,
        )
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=512,
                temperature=LLM_TEMPERATURE,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.content[0].text.strip()
            json_match = re.search(r'\{.*\}', raw, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except Exception as e:
            pass
        return {"edge_attenuation_mu_att": 0.5, "evidence_corroboration": "low",
                "fired_templates": [], "diagnostic_notes": "LLM call failed"}
