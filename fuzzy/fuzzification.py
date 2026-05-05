"""
Fuzzification module — converts crisp edge/node attributes to linguistic values
used by the fuzzy inference engine and the CI Skill.
"""
from __future__ import annotations
from config import FRAME
from fuzzy.tfn import TFN, LINGUISTIC_TFNS, crisp_to_label


def fuzzify_buffer_inventory(b: str | float) -> str:
    """
    b(e): buffer-inventory indicator.
    Paper uses {L, M, H} as edge attribute; pass-through if already a label.
    """
    if isinstance(b, str) and b in FRAME:
        return b
    v = float(b)
    if v < 0.33:
        return "L"
    elif v < 0.67:
        return "M"
    return "H"


def fuzzify_substitutability(kappa: str | float) -> str:
    """κ(e) ∈ {VL, L, M, H, VH} — pass-through if already a label."""
    if isinstance(kappa, str) and kappa in FRAME:
        return kappa
    return crisp_to_label(float(kappa))


def fuzzify_lead_time_slack(slack_days: float, tau_slack: float = 7.0) -> str:
    """
    Lead-time slack relative to threshold τ_slack (default 7 days).
    slack > τ → H; slack ≈ τ → M; slack < τ → L.
    """
    ratio = slack_days / tau_slack
    if ratio >= 1.5:
        return "H"
    elif ratio >= 0.75:
        return "M"
    return "L"


def fuzzify_regulatory_approval(r: bool | str) -> bool:
    """r(e): regulatory approval required for this supply edge."""
    if isinstance(r, bool):
        return r
    return str(r).upper() in ("TRUE", "YES", "1")


def fuzzify_cold_chain(c: bool | str) -> bool:
    """c(e): cold-chain requirement."""
    if isinstance(c, bool):
        return c
    return str(c).upper() in ("TRUE", "YES", "1")


def fuzzify_second_source(s: str | float) -> str:
    """s(e): second-source availability — {L, M, H}."""
    if isinstance(s, str) and s in FRAME:
        return s
    v = float(s)
    if v < 0.33:
        return "L"
    elif v < 0.67:
        return "M"
    return "H"


def edge_criticality_class(edge_attrs: dict) -> str:
    """
    Derive criticality class from edge attributes.
    High: regulatory required AND low second-source AND cold-chain or high lead-time.
    """
    r = fuzzify_regulatory_approval(edge_attrs.get("r", False))
    s = fuzzify_second_source(edge_attrs.get("s", "M"))
    kappa = fuzzify_substitutability(edge_attrs.get("kappa", "M"))
    b = fuzzify_buffer_inventory(edge_attrs.get("b", "M"))

    score = 0
    if r:
        score += 2
    if s in ("L", "VL"):
        score += 2
    if kappa in ("L", "VL"):
        score += 1
    if b in ("L", "VL"):
        score += 1

    if score >= 5:
        return "VH"
    elif score >= 3:
        return "H"
    elif score >= 2:
        return "M"
    elif score >= 1:
        return "L"
    return "VL"
