"""
Skill tuple S = (τ, P, F, T, B) as defined in the paper (§3.1).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date
from fuzzy.mamdani import InferenceTemplate, MamdaniEngine
from config import SKILL_TYPES


@dataclass
class SkillBenchmark:
    """B component: performance benchmark for a Skill."""
    gamma: float = 0.0            # γ(S) expert agreement rate
    delta: float = 0.0            # δ(S) mean deviation on [0,1]
    skill_trace_mean: float = 0.0
    version: str = "1.0"
    approval_date: date | None = None
    per_template_metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class Skill:
    """
    S = (τ, P, F, T, B)
    τ: decision type ∈ {LA, IA, VA, ME, RP, CI}
    P: decision patterns dict (keyed by (edge_type, criticality_class))
    F: fuzzification config dict
    T: list of InferenceTemplate (weighted IF-THEN rules)
    B: SkillBenchmark
    """
    tau: str                                          # decision type
    patterns: dict[tuple, dict] = field(default_factory=dict)    # P
    fuzzification: dict = field(default_factory=dict)            # F
    templates: list[InferenceTemplate] = field(default_factory=list)  # T
    benchmark: SkillBenchmark = field(default_factory=SkillBenchmark) # B
    _engine: MamdaniEngine | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        assert self.tau in SKILL_TYPES, f"Unknown skill type: {self.tau}"
        self._engine = MamdaniEngine(templates=self.templates)

    @property
    def engine(self) -> MamdaniEngine:
        if self._engine is None:
            self._engine = MamdaniEngine(templates=self.templates)
        return self._engine

    def infer(self, inputs: dict) -> dict:
        return self.engine.infer(inputs)

    def update_template_weight(self, template_id: str, new_weight: float) -> None:
        """Expert-gated feedback loop weight update."""
        self.engine.update_weight(template_id, new_weight)
        for tmpl in self.templates:
            if tmpl.template_id == template_id:
                tmpl.weight = new_weight
                break

    def update_benchmark(self, gamma: float, delta: float, trace_mean: float) -> None:
        self.benchmark.gamma = gamma
        self.benchmark.delta = delta
        self.benchmark.skill_trace_mean = trace_mean
