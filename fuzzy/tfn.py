"""
Triangular Fuzzy Number (TFN) operations.
TFN is defined as (l, m, u) where l ≤ m ≤ u on [0,1].
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from config import TFN_SCALE, FRAME


@dataclass(frozen=True)
class TFN:
    l: float
    m: float
    u: float

    def __post_init__(self):
        assert self.l <= self.m <= self.u, f"TFN invariant violated: {self}"
        assert 0.0 <= self.l and self.u <= 1.0, f"TFN out of [0,1]: {self}"

    @classmethod
    def from_label(cls, label: str) -> "TFN":
        return cls(*TFN_SCALE[label])

    def defuzzify(self) -> float:
        """Centroid defuzzification: (l + m + u) / 3."""
        return (self.l + self.m + self.u) / 3.0

    def membership(self, x: float) -> float:
        """Triangular membership function μ(x)."""
        if x <= self.l or x >= self.u:
            return 0.0
        if x <= self.m:
            return (x - self.l) / (self.m - self.l) if self.m > self.l else 1.0
        return (self.u - x) / (self.u - self.m) if self.u > self.m else 1.0

    def __add__(self, other: "TFN") -> "TFN":
        return TFN(
            min(1.0, self.l + other.l),
            min(1.0, self.m + other.m),
            min(1.0, self.u + other.u),
        )

    def __mul__(self, scalar: float) -> "TFN":
        return TFN(
            max(0.0, min(1.0, self.l * scalar)),
            max(0.0, min(1.0, self.m * scalar)),
            max(0.0, min(1.0, self.u * scalar)),
        )

    def __rmul__(self, scalar: float) -> "TFN":
        return self.__mul__(scalar)


# Prebuilt linguistic scale TFNs
LINGUISTIC_TFNS = {label: TFN.from_label(label) for label in FRAME}


def label_to_tfn(label: str) -> TFN:
    return LINGUISTIC_TFNS[label]


def crisp_to_label(value: float) -> str:
    """Map a crisp [0,1] value to the closest linguistic label by centroid."""
    centroids = {k: v.defuzzify() for k, v in LINGUISTIC_TFNS.items()}
    return min(centroids, key=lambda k: abs(centroids[k] - value))


def aggregate_tfns(tfns: list[TFN], weights: list[float] | None = None) -> TFN:
    """Weighted average of TFNs. Uniform weights if None."""
    if not tfns:
        raise ValueError("Empty TFN list")
    n = len(tfns)
    w = [1.0 / n] * n if weights is None else weights
    total_w = sum(w)
    l = sum(t.l * wi for t, wi in zip(tfns, w)) / total_w
    m = sum(t.m * wi for t, wi in zip(tfns, w)) / total_w
    u = sum(t.u * wi for t, wi in zip(tfns, w)) / total_w
    return TFN(
        max(0.0, min(1.0, l)),
        max(0.0, min(1.0, m)),
        max(0.0, min(1.0, u)),
    )
