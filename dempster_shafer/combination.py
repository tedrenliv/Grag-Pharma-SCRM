"""
Dempster's rule of combination and sequential DS combination.
Implements DS_combine from the paper (RWM-25 §3.7.3).
"""
from __future__ import annotations
from dempster_shafer.bpa import BPA, THETA, FocalElement
from config import FRAME_SET


def dempster_combine(m1: BPA, m2: BPA) -> BPA:
    """
    Dempster's rule: (m1 ⊕ m2)(A) = Σ_{B∩C=A} m1(B)·m2(C) / (1 - K)
    where K = Σ_{B∩C=∅} m1(B)·m2(C) is the conflict factor.
    Raises ValueError if K = 1 (total conflict).
    """
    # Compute unnormalised joint masses
    joint: dict[FocalElement, float] = {}
    conflict = 0.0

    for a, ma in m1.masses.items():
        for b, mb in m2.masses.items():
            intersection = a & b
            if not intersection:
                conflict += ma * mb
            else:
                joint[intersection] = joint.get(intersection, 0.0) + ma * mb

    if conflict >= 1.0 - 1e-9:
        raise ValueError(f"Total conflict K={conflict:.4f}: BPAs are incompatible")

    norm = 1.0 - conflict
    normalised = {k: v / norm for k, v in joint.items()}
    return BPA(normalised)


def ds_combine_sequence(bpas: list[BPA]) -> BPA:
    """
    Sequential Dempster combination ⊕ over a list of BPAs.
    ⊕_{u ∈ N_in(v)} m_u  (used in cascade propagation Eq. 4).
    """
    if not bpas:
        return BPA.vacuous()
    result = bpas[0]
    for bpa in bpas[1:]:
        result = dempster_combine(result, bpa)
    return result


def ds_combine_local_and_upstream(
    m_local: BPA,
    upstream_bpas: list[BPA],
) -> BPA:
    """
    Eq. 4 top-level combination:
    m_IA(v) = DS_combine(m_IA^local(v), ⊕_{u ∈ N_in(v)} attenuated_upstream)
    """
    if not upstream_bpas:
        return m_local
    combined_upstream = ds_combine_sequence(upstream_bpas)
    return dempster_combine(m_local, combined_upstream)
