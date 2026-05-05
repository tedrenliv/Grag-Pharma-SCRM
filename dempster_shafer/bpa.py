"""
Basic Probability Assignment (BPA) over the frame of discernment Θ = {VL, L, M, H, VH}.
Implements the mass function m: 2^Θ → [0,1] with Σ m(A) = 1.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import FrozenSet
import numpy as np
from config import FRAME, FRAME_SET


# A focal element is any non-empty subset of Θ, represented as frozenset.
FocalElement = FrozenSet[str]
THETA: FocalElement = frozenset(FRAME)   # the full frame (vacuous mass)


@dataclass
class BPA:
    """
    Mass function over 2^Θ.  Only focal elements (m > 0) are stored.
    The remaining mass is implicitly 0.
    """
    masses: dict[FocalElement, float] = field(default_factory=dict)

    def __post_init__(self):
        self._normalise()

    def _normalise(self):
        total = sum(self.masses.values())
        if abs(total - 1.0) > 1e-6:
            if total > 1e-9:
                self.masses = {k: v / total for k, v in self.masses.items()}
            else:
                self.masses = {THETA: 1.0}
        # Remove near-zero entries
        self.masses = {k: v for k, v in self.masses.items() if v > 1e-9}

    # ── Constructors ──────────────────────────────────────────────────────────

    @classmethod
    def from_label(cls, label: str, certainty: float = 0.80) -> "BPA":
        """Single-hypothesis BPA with partial mass on one label and rest on Θ."""
        assert label in FRAME_SET
        return cls({frozenset({label}): certainty, THETA: 1.0 - certainty})

    @classmethod
    def from_dict(cls, d: dict) -> "BPA":
        """d maps label strings (or frozensets) to mass values."""
        converted = {}
        for k, v in d.items():
            if isinstance(k, str):
                if k == "Theta":
                    converted[THETA] = v
                else:
                    converted[frozenset({k})] = v
            else:
                converted[frozenset(k)] = v
        return cls(converted)

    @classmethod
    def vacuous(cls) -> "BPA":
        """Vacuous BPA: all mass on Θ (complete ignorance)."""
        return cls({THETA: 1.0})

    # ── Properties ────────────────────────────────────────────────────────────

    def belief(self, hypothesis: FocalElement) -> float:
        """Bel(A) = Σ_{B ⊆ A} m(B)."""
        return sum(v for k, v in self.masses.items() if k.issubset(hypothesis))

    def plausibility(self, hypothesis: FocalElement) -> float:
        """Pl(A) = Σ_{B ∩ A ≠ ∅} m(B)."""
        return sum(v for k, v in self.masses.items() if k & hypothesis)

    def interval(self, hypothesis: FocalElement) -> tuple[float, float]:
        return (self.belief(hypothesis), self.plausibility(hypothesis))

    def interval_width(self) -> float:
        """Mean Pl–Bel interval width across singleton hypotheses."""
        widths = [self.plausibility(frozenset({h})) - self.belief(frozenset({h}))
                  for h in FRAME]
        return float(np.mean(widths))

    def defuzzify(self) -> float:
        """
        Pignistic probability (BetP) defuzzification.
        BetP({x}) = Σ_{A ∋ x} m(A) / |A|.
        """
        pignistic = {}
        for label in FRAME:
            pignistic[label] = sum(
                v / len(k) for k, v in self.masses.items() if label in k and len(k) > 0
            )
        # Weighted centroid using TFN centroids
        from fuzzy.tfn import LINGUISTIC_TFNS
        return sum(pignistic.get(lbl, 0.0) * LINGUISTIC_TFNS[lbl].defuzzify() for lbl in FRAME)

    def most_likely_label(self) -> str:
        """Return the singleton label with highest pignistic probability."""
        from fuzzy.tfn import LINGUISTIC_TFNS
        pignistic = {}
        for label in FRAME:
            pignistic[label] = sum(
                v / len(k) for k, v in self.masses.items() if label in k
            )
        return max(pignistic, key=pignistic.get)

    def conflict_factor(self, other: "BPA") -> float:
        """Dempster conflict factor K between self and other."""
        k = 0.0
        for a, ma in self.masses.items():
            for b, mb in other.masses.items():
                if a & b == frozenset():   # empty intersection
                    k += ma * mb
        return k

    def to_dict(self) -> dict[str, float]:
        """Human-readable dict with string keys."""
        result = {}
        for k, v in self.masses.items():
            if k == THETA:
                result["Theta"] = v
            elif len(k) == 1:
                result[next(iter(k))] = v
            else:
                result[str(sorted(k))] = v
        return result
