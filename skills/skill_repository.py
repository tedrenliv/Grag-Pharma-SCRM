"""
Skill Repository — the six Skills of the framework (Layer 4).
LA, IA, VA, ME, RP are standard RWM-25 Skills; CI is the new addition.
"""
from __future__ import annotations
from skills.base import Skill, SkillBenchmark
from skills.ci_skill import build_ci_skill
from fuzzy.mamdani import InferenceTemplate


def _make_la_skill() -> Skill:
    """Likelihood Assessment Skill."""
    templates = [
        InferenceTemplate("T_LA-1", {"incident_frequency": {"H", "VH"}, "trend": {"H", "VH"}},
                          "H", weight=0.80),
        InferenceTemplate("T_LA-2", {"incident_frequency": {"M"}, "trend": {"M"}},
                          "M", weight=0.70),
        InferenceTemplate("T_LA-3", {"incident_frequency": {"L", "VL"}, "trend": {"L", "VL"}},
                          "L", weight=0.75),
        InferenceTemplate("T_LA-4", {"incident_frequency": {"H", "VH"}, "lead_time": {"H", "VH"}},
                          "VH", weight=0.65),
    ]
    return Skill(tau="LA", templates=templates,
                 benchmark=SkillBenchmark(gamma=0.72, delta=0.08, version="2.0"))


def _make_ia_skill() -> Skill:
    """Impact Assessment Skill (node-independent; baseline for CI comparison)."""
    templates = [
        InferenceTemplate("T_IA-1", {"severity_precedent": {"H", "VH"}, "scope": {"H", "VH"}},
                          "H", weight=0.85),
        InferenceTemplate("T_IA-2", {"severity_precedent": {"M"}, "scope": {"M"}},
                          "M", weight=0.72),
        InferenceTemplate("T_IA-3", {"severity_precedent": {"L", "VL"}},
                          "L", weight=0.70),
        InferenceTemplate("T_IA-4", {"severity_precedent": {"H", "VH"}, "patient_safety": {"H", "VH"}},
                          "VH", weight=0.90),
    ]
    return Skill(tau="IA", templates=templates,
                 benchmark=SkillBenchmark(gamma=0.68, delta=0.10, version="2.0"))


def _make_va_skill() -> Skill:
    """Vulnerability Assessment Skill."""
    templates = [
        InferenceTemplate("T_VA-1", {"buffer_stock": {"L", "VL"}, "second_source": {"L", "VL"}},
                          "H", weight=0.82),
        InferenceTemplate("T_VA-2", {"buffer_stock": {"H"}, "second_source": {"H"}},
                          "L", weight=0.78),
        InferenceTemplate("T_VA-3", {"regulatory_gap": {"H", "VH"}},
                          "H", weight=0.75),
        InferenceTemplate("T_VA-4", {"buffer_stock": {"M"}, "second_source": {"M"}},
                          "M", weight=0.65),
    ]
    return Skill(tau="VA", templates=templates,
                 benchmark=SkillBenchmark(gamma=0.70, delta=0.09, version="2.0"))


def _make_me_skill() -> Skill:
    """Mitigation Effectiveness Skill."""
    templates = [
        InferenceTemplate("T_ME-1", {"strategy_precedent": {"H", "VH"}, "cost": {"L", "M"}},
                          "H", weight=0.80),
        InferenceTemplate("T_ME-2", {"strategy_precedent": {"M"}, "implementation_lag": {"M"}},
                          "M", weight=0.70),
        InferenceTemplate("T_ME-3", {"strategy_precedent": {"L", "VL"}, "implementation_lag": {"H", "VH"}},
                          "L", weight=0.65),
    ]
    return Skill(tau="ME", templates=templates,
                 benchmark=SkillBenchmark(gamma=0.65, delta=0.12, version="2.0"))


def _make_rp_skill() -> Skill:
    """Risk Prioritisation Skill (portfolio-level)."""
    templates = [
        InferenceTemplate("T_RP-1", {"likelihood": {"H", "VH"}, "impact": {"H", "VH"}},
                          "VH", weight=0.90),
        InferenceTemplate("T_RP-2", {"likelihood": {"M"}, "impact": {"H", "VH"}},
                          "H", weight=0.80),
        InferenceTemplate("T_RP-3", {"likelihood": {"H", "VH"}, "impact": {"M"}},
                          "H", weight=0.75),
        InferenceTemplate("T_RP-4", {"likelihood": {"L", "VL"}, "impact": {"L", "VL"}},
                          "L", weight=0.70),
        InferenceTemplate("T_RP-5", {"likelihood": {"M"}, "impact": {"M"}},
                          "M", weight=0.68),
    ]
    return Skill(tau="RP", templates=templates,
                 benchmark=SkillBenchmark(gamma=0.75, delta=0.07, version="2.0"))


class SkillRepository:
    """Registry of all six Skills. Thread-safe read; expert update via update_weight."""

    def __init__(self):
        self._skills: dict[str, Skill] = {
            "LA": _make_la_skill(),
            "IA": _make_ia_skill(),
            "VA": _make_va_skill(),
            "ME": _make_me_skill(),
            "RP": _make_rp_skill(),
            "CI": build_ci_skill(),
        }

    def get(self, tau: str) -> Skill:
        if tau not in self._skills:
            raise KeyError(f"Unknown skill type: {tau}")
        return self._skills[tau]

    def update_weight(self, tau: str, template_id: str, new_weight: float) -> None:
        self._skills[tau].update_template_weight(template_id, new_weight)

    def update_benchmark(self, tau: str, gamma: float, delta: float, trace_mean: float) -> None:
        self._skills[tau].update_benchmark(gamma, delta, trace_mean)

    def list_skills(self) -> list[str]:
        return list(self._skills.keys())
