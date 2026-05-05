"""
KPI computation for all four evaluation tiers.
Tier 1: RAG component (recall@10, precision@10, faithfulness, citation completeness)
Tier 2: Skill-reasoning (γ_S, δ_S, PropDepth, DS conflict K, BP interval width, SkillTrace)
Tier 3: SCRM outcome (replay recall, tier-n discovery, throughput, decision concurrence)
Tier 4: Within-domain consistency (UK-Thailand)
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Any
from dempster_shafer.bpa import BPA


# ── Tier 1: RAG KPIs ─────────────────────────────────────────────────────────

def recall_at_k(
    retrieved_chunk_ids: list[str],
    relevant_chunk_ids: set[str],
    k: int = 10,
) -> float:
    """Recall@k = |retrieved_top_k ∩ relevant| / |relevant|."""
    if not relevant_chunk_ids:
        return 0.0
    top_k = set(retrieved_chunk_ids[:k])
    return len(top_k & relevant_chunk_ids) / len(relevant_chunk_ids)


def precision_at_k(
    retrieved_chunk_ids: list[str],
    relevant_chunk_ids: set[str],
    k: int = 10,
) -> float:
    """Precision@k = |retrieved_top_k ∩ relevant| / k."""
    if k == 0:
        return 0.0
    top_k = set(retrieved_chunk_ids[:k])
    return len(top_k & relevant_chunk_ids) / k


def recall_at_k_stratified(
    retrieved_chunk_ids: list[str],
    relevant_tier_high: set[str],    # tier >= 2 relevant chunks
    relevant_tier_low: set[str],     # tier 0/1 relevant chunks
    k: int = 10,
) -> dict[str, float]:
    """H1 metric: stratified recall@10 by evidence tier."""
    return {
        "T0_1": recall_at_k(retrieved_chunk_ids, relevant_tier_low, k),
        "Tge2": recall_at_k(retrieved_chunk_ids, relevant_tier_high, k),
    }


def faithfulness_score(extracted_facts: list[dict], chunk_texts: dict[str, str]) -> float:
    """
    NLI-style grounding check proxy:
    fraction of facts whose source_chunk_id is present in retrieved chunks.
    (Full NLI requires a separate model; this is the citation-presence proxy.)
    """
    if not extracted_facts:
        return 0.0
    grounded = sum(
        1 for f in extracted_facts
        if f.get("source_chunk_id") in chunk_texts
    )
    return grounded / len(extracted_facts)


def citation_completeness(extracted_facts: list[dict], chunk_texts: dict[str, str]) -> float:
    """Fraction of extracted facts with at least one valid source citation."""
    return faithfulness_score(extracted_facts, chunk_texts)


# ── Tier 2: Skill KPIs ───────────────────────────────────────────────────────

@dataclass
class SkillKPIs:
    gamma_s: float          # expert agreement rate
    delta_s: float          # mean absolute deviation on [0,1]
    gamma_ci: float         # cascade-case agreement rate
    delta_ci: float         # cascade-case deviation
    prop_depth_mean: float  # mean propagation depth activated
    ds_conflict_k: float    # Dempster-Shafer conflict factor
    bp_interval_width: float # belief-plausibility interval width
    skill_trace_mean: float  # human-rated completeness 0-5


def compute_skill_kpis(
    assessments: list[dict],
    expert_labels: list[str],
) -> SkillKPIs:
    """
    Compute Tier-2 KPIs from assessment outputs and expert ground-truth labels.
    assessments: list of dicts with keys 'label', 'crisp', 'bpa', 'propagation_depth'
    """
    from fuzzy.tfn import LINGUISTIC_TFNS
    n = len(assessments)
    if n == 0:
        return SkillKPIs(0, 0, 0, 0, 0, 0, 0, 0)

    agreed = sum(1 for a, e in zip(assessments, expert_labels) if a.get("label") == e)
    gamma_s = agreed / n

    deltas = []
    for a, e in zip(assessments, expert_labels):
        pred_crisp = LINGUISTIC_TFNS.get(a.get("label", "M")).defuzzify()
        true_crisp = LINGUISTIC_TFNS.get(e, {}).defuzzify() if hasattr(LINGUISTIC_TFNS.get(e, None), 'defuzzify') else 0.5
        deltas.append(abs(pred_crisp - true_crisp))
    delta_s = float(np.mean(deltas)) if deltas else 0.0

    cascade_mask = [a.get("is_cascade", False) for a in assessments]
    cascade_agree = [
        1 for a, e, m in zip(assessments, expert_labels, cascade_mask)
        if m and a.get("label") == e
    ]
    gamma_ci = sum(cascade_agree) / max(1, sum(cascade_mask))
    delta_ci = float(np.mean([
        d for d, m in zip(deltas, cascade_mask) if m
    ])) if any(cascade_mask) else 0.0

    depths = [a.get("propagation_depth", 0) for a in assessments]
    prop_depth_mean = float(np.mean(depths))

    conflicts = [a.get("ds_conflict", 0.0) for a in assessments]
    ds_conflict_k = float(np.mean(conflicts))

    widths = [a.get("bp_width", 0.0) for a in assessments]
    bp_interval_width = float(np.mean(widths))

    traces = [a.get("skill_trace_score", 0.0) for a in assessments]
    skill_trace_mean = float(np.mean(traces))

    return SkillKPIs(gamma_s, delta_s, gamma_ci, delta_ci,
                     prop_depth_mean, ds_conflict_k, bp_interval_width, skill_trace_mean)


# ── Tier 3: SCRM Outcome KPIs ────────────────────────────────────────────────

def replay_recall(
    predicted_flags: list[bool],
    ground_truth_flags: list[bool],
) -> float:
    """Fraction of ground-truth shortage events correctly flagged."""
    n_true = sum(ground_truth_flags)
    if n_true == 0:
        return 0.0
    return sum(p and g for p, g in zip(predicted_flags, ground_truth_flags)) / n_true


def tier_n_discovery_rate(
    discovered_upstream_nodes: set[str],
    affected_upstream_nodes: set[str],
) -> float:
    """Fraction of affected tier-≥2 nodes surfaced in top-k output."""
    if not affected_upstream_nodes:
        return 0.0
    return len(discovered_upstream_nodes & affected_upstream_nodes) / len(affected_upstream_nodes)


def throughput(n_risk_factors: int, analyst_hours: float) -> float:
    """Risks assessed per analyst-hour."""
    return n_risk_factors / analyst_hours if analyst_hours > 0 else 0.0


# ── Tier 4: UK-Thailand Consistency ──────────────────────────────────────────

def tost_equivalence(
    uk_uplifts: np.ndarray,
    th_uplifts: np.ndarray,
    margin_fraction: float = 0.15,
) -> dict:
    """
    Two one-sided t-tests (TOST) for ±15% equivalence (H5).
    Tests whether TH uplift is within ±15% of UK uplift.
    """
    from scipy import stats
    uk_mean = uk_uplifts.mean()
    th_mean = th_uplifts.mean()
    margin = abs(margin_fraction * uk_mean)

    diff = th_uplifts - uk_mean
    _, p_lo = stats.ttest_1samp(diff, popmean=-margin, alternative="greater")
    _, p_hi = stats.ttest_1samp(diff, popmean=+margin, alternative="less")
    tost_p = max(p_lo, p_hi)
    rel_diff_pct = (th_mean - uk_mean) / abs(uk_mean) * 100 if abs(uk_mean) > 1e-9 else 0.0

    return {
        "uk_mean_uplift": float(uk_mean),
        "th_mean_uplift": float(th_mean),
        "relative_diff_pct": float(rel_diff_pct),
        "tost_p": float(tost_p),
        "equivalent": tost_p < 0.05,
        "margin_pct": margin_fraction * 100,
    }
