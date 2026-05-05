"""
Mamdani fuzzy inference engine.
Templates are weighted IF-THEN rules with TFN antecedents/consequents.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import numpy as np
from fuzzy.tfn import TFN, LINGUISTIC_TFNS, aggregate_tfns
from config import FRAME


@dataclass
class InferenceTemplate:
    template_id: str
    antecedents: dict[str, set[str]]  # variable_name -> set of linguistic labels
    consequent_label: str
    weight: float = 1.0

    def firing_strength(self, inputs: dict[str, Any]) -> float:
        """
        Mamdani AND-aggregation: min of membership degrees across antecedents.
        inputs maps variable_name -> linguistic_label or crisp float.
        """
        strengths = []
        for var, acceptable_labels in self.antecedents.items():
            val = inputs.get(var)
            if val is None:
                return 0.0
            if isinstance(val, str):
                strengths.append(1.0 if val in acceptable_labels else 0.0)
            else:
                # crisp value: max membership over acceptable labels
                mu = max(LINGUISTIC_TFNS[lbl].membership(float(val))
                         for lbl in acceptable_labels)
                strengths.append(mu)
        return min(strengths) if strengths else 0.0


@dataclass
class MamdaniEngine:
    templates: list[InferenceTemplate] = field(default_factory=list)

    def infer(self, inputs: dict[str, Any]) -> dict:
        """
        Run all templates and aggregate consequents by weighted centroid.
        Returns: {
            'defuzzified': float,
            'label': str,
            'fired': list of (template_id, firing_strength, consequent_label),
            'output_tfn': TFN,
        }
        """
        fired = []
        for tmpl in self.templates:
            fs = tmpl.firing_strength(inputs)
            if fs > 1e-6:
                fired.append((tmpl.template_id, fs * tmpl.weight, tmpl.consequent_label))

        if not fired:
            # No rules fire — return vacuous mid-scale output
            mid_tfn = LINGUISTIC_TFNS["M"]
            return {
                "defuzzified": mid_tfn.defuzzify(),
                "label": "M",
                "fired": [],
                "output_tfn": mid_tfn,
            }

        # Aggregate fired consequents (weighted by firing strength × template weight)
        tfns = [LINGUISTIC_TFNS[lbl] for _, _, lbl in fired]
        weights = [fs for _, fs, _ in fired]
        out_tfn = aggregate_tfns(tfns, weights)
        defuzz = out_tfn.defuzzify()

        label = min(FRAME, key=lambda k: abs(LINGUISTIC_TFNS[k].defuzzify() - defuzz))
        return {
            "defuzzified": defuzz,
            "label": label,
            "fired": fired,
            "output_tfn": out_tfn,
        }

    def update_weight(self, template_id: str, new_weight: float) -> None:
        for tmpl in self.templates:
            if tmpl.template_id == template_id:
                tmpl.weight = max(0.0, new_weight)
                return
        raise KeyError(f"Template not found: {template_id}")
