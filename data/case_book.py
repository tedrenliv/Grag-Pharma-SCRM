"""
16-case pharmaceutical disruption case book (§4.4).
13 retrospective + 3 prospective slots.
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class DisruptionCase:
    case_id: str
    name: str
    year: str
    tier_of_origin: list[int]
    tier_of_impact: int
    anchor_nodes: list[str]
    propagation_path: str
    final_severity_label: str
    final_severity_crisp: float
    arm: str              # "retrospective" | "prospective"
    sub_context: str      # "UK" | "Thailand" | "Both"
    primary_sources: list[str] = field(default_factory=list)
    notes: str = ""


CASE_BOOK: list[DisruptionCase] = [
    # ── Retrospective arm (13 cases) ─────────────────────────────────────────
    DisruptionCase(
        "C01", "NHS PPE Crisis", "2020",
        tier_of_origin=[3, 4], tier_of_impact=0,
        anchor_nodes=["T1_NHS_Supply_Chain", "T0_NHS_Trust_A",
                      "T4_Meltblown_PP_China", "T4_Nonwoven_PP_Malaysia"],
        propagation_path="T4 raw-material constraint + T3 capacity ceiling + demand surge → T1 stock-out → T0 shortage",
        final_severity_label="VH", final_severity_crisp=0.92,
        arm="retrospective", sub_context="UK",
        primary_sources=["DHSC (2020)", "NAO PPE Report 2021"],
        notes="Substitutability high commercially but constrained by regulatory standards (BS EN 14683).",
    ),
    DisruptionCase(
        "C02", "Iodinated Contrast Media", "2022",
        tier_of_origin=[2, 3], tier_of_impact=0,
        anchor_nodes=["T2_GE_Healthcare_Shanghai", "T2_GE_Healthcare_UK",
                      "T1_NHS_Supply_Chain", "T0_NHS_Trust_A"],
        propagation_path="Shanghai lockdown → T2 suspension → T1 stock-out → T0 imaging rationing (4-6 weeks)",
        final_severity_label="H", final_severity_crisp=0.83,
        arm="retrospective", sub_context="Both",
        primary_sources=["MHRA (2022)", "EMA (2022)", "Reuters Apr 2022"],
        notes="Canonical case for worked example §6. Both UK and Thailand sub-graphs anchored.",
    ),
    DisruptionCase(
        "C03", "Hormone Replacement Therapy", "2022-23",
        tier_of_origin=[2], tier_of_impact=0,
        anchor_nodes=["T2_Theramex", "T2_Besins_Healthcare", "T2_Mylan_Viatris",
                      "T0_Community_Pharmacy_UK"],
        propagation_path="Demand surge + T2 capacity ceiling → T1 allocation → T0 dispensary shortage",
        final_severity_label="H", final_severity_crisp=0.75,
        arm="retrospective", sub_context="UK",
        primary_sources=["DHSC (2023)", "HC Health and Social Care Committee"],
        notes="Demand-driven cascade; no upstream API failure.",
    ),
    DisruptionCase(
        "C04", "ADHD Medications (Methylphenidate/Lisdexamfetamine)", "2023-24",
        tier_of_origin=[2, 3], tier_of_impact=0,
        anchor_nodes=["T2_Takeda", "T2_Janssen", "T3_Controlled_Drug_API"],
        propagation_path="Demand surge + controlled-drug API quota + T2 capacity → T0 stock-out",
        final_severity_label="H", final_severity_crisp=0.75,
        arm="retrospective", sub_context="UK",
        primary_sources=["MHRA (2024)", "Royal College of Psychiatrists"],
        notes="Controlled-drug regulation r(e)=TRUE. Tests T_CI-3.",
    ),
    DisruptionCase(
        "C05", "GLP-1 Agonists (Semaglutide/Tirzepatide)", "2022-24",
        tier_of_origin=[2], tier_of_impact=0,
        anchor_nodes=["T2_Novo_Nordisk", "T2_Eli_Lilly"],
        propagation_path="Off-label demand surge → T2 capacity ceiling → T1 allocation → T0 restriction",
        final_severity_label="H", final_severity_crisp=0.78,
        arm="retrospective", sub_context="Both",
        primary_sources=["MHRA notifications", "Diabetes UK", "EMA"],
        notes="Demand-driven; mirror image of C02 supply-driven.",
    ),
    DisruptionCase(
        "C06", "Amoxicillin (UK Strep A Wave)", "2022-23",
        tier_of_origin=[2], tier_of_impact=0,
        anchor_nodes=["T2_Wockhardt_UK", "T2_Teva", "T0_Community_Pharmacy_UK"],
        propagation_path="Strep A wave → paediatric prescribing surge → T2 capacity → SSPs issued",
        final_severity_label="H", final_severity_crisp=0.72,
        arm="retrospective", sub_context="UK",
        primary_sources=["UKHSA (2023)", "NHS England SSP Dec 2022"],
        notes="Seasonal driver tests freshness term φ(c,t).",
    ),
    DisruptionCase(
        "C07", "Ranitidine NDMA Recall", "2019-20",
        tier_of_origin=[3], tier_of_impact=0,
        anchor_nodes=["T3_Saraca_Labs_API", "T2_Saraca_Finished", "T0_Community_Pharmacy_UK"],
        propagation_path="API contamination → T2 cascading recalls → T1 withdrawal → T0 unavailability",
        final_severity_label="VH", final_severity_crisp=0.90,
        arm="retrospective", sub_context="Both",
        primary_sources=["EMA (2019)", "FDA referral", "Pink Sheet"],
        notes="Classic upstream-API cascade. Multi-tier-2 fan-out from T3 fault.",
    ),
    DisruptionCase(
        "C08", "Valsartan/Sartan Class NDMA", "2018-19",
        tier_of_origin=[3], tier_of_impact=0,
        anchor_nodes=["T3_Zhejiang_Huahai_API", "T2_Zhejiang_Huahai_Fin"],
        propagation_path="T3 API contamination → class-wide T2 recalls → UK/EU primary care stock-out",
        final_severity_label="H", final_severity_crisp=0.86,
        arm="retrospective", sub_context="Both",
        primary_sources=["FDA (2018)", "EMA referral", "MHRA recalls"],
        notes="Class-wide propagation: multiple T2 share single T3 ancestor.",
    ),
    DisruptionCase(
        "C09", "Heparin OSCS Contamination", "2007-08",
        tier_of_origin=[4], tier_of_impact=0,
        anchor_nodes=["T4_Raw_Heparin_China", "T3_Sci_Protein_Labs", "T2_Baxter_PR"],
        propagation_path="T4 adulteration → T3 contamination → T2 distribution → T0 patient harm",
        final_severity_label="VH", final_severity_crisp=0.95,
        arm="retrospective", sub_context="Both",
        primary_sources=["FDA Heparin Investigation", "Kishimoto NEJM 2008"],
        notes="Only T4-origin case; tests K≥4 propagation depth.",
    ),
    DisruptionCase(
        "C10", "EpiPen Manufacturing Constraints", "2017-19",
        tier_of_origin=[2], tier_of_impact=0,
        anchor_nodes=["T2_Pfizer_Meridian", "T0_Community_Pharmacy_UK"],
        propagation_path="T2 manufacturing constraints → multi-year supply restrictions → MHRA permitted expired device use",
        final_severity_label="H", final_severity_crisp=0.72,
        arm="retrospective", sub_context="UK",
        primary_sources=["FDA Drug Shortages", "MHRA EpiPen extension notices"],
        notes="Buffer inventory (expired-device extension) attenuates apparent impact — T_CI-2.",
    ),
    DisruptionCase(
        "C11", "Saline IV Solutions (Hurricane Maria)", "2017-18",
        tier_of_origin=[2], tier_of_impact=0,
        anchor_nodes=["T2_Baxter_PR", "T1_NHS_Supply_Chain"],
        propagation_path="T2 single-plant flood → multi-month IV-fluid shortage cascade",
        final_severity_label="H", final_severity_crisp=0.78,
        arm="retrospective", sub_context="UK",
        primary_sources=["FDA (2017)", "ASHP shortages", "US Senate Finance"],
        notes="Single-plant exposure (low s(e), low b(e)). κ=M.",
    ),
    DisruptionCase(
        "C12", "Tamoxifen", "2022",
        tier_of_origin=[2], tier_of_impact=0,
        anchor_nodes=["T2_Wockhardt_UK", "T2_Teva", "T2_Mylan_Viatris"],
        propagation_path="T2 capacity issue → T1 allocation → T0 substitution between strengths",
        final_severity_label="M", final_severity_crisp=0.65,
        arm="retrospective", sub_context="UK",
        primary_sources=["MHRA shortage notifications 2022"],
        notes="Mid-severity case; tests calibration of moderate impacts.",
    ),
    DisruptionCase(
        "C13", "Fluconazole Oral Suspension", "2023",
        tier_of_origin=[2], tier_of_impact=0,
        anchor_nodes=["T2_Teva"],
        propagation_path="T2 oral-suspension capacity issue → SSP for alternative dosing",
        final_severity_label="M", final_severity_crisp=0.55,
        arm="retrospective", sub_context="UK",
        primary_sources=["MHRA SSP 2023"],
        notes="Lower-severity case; tests false-positive avoidance.",
    ),

    # ── Prospective arm (3 slots — populated from live feeds) ─────────────────
    DisruptionCase(
        "P01", "Thailand COVID-19 API Import Disruption", "2021",
        tier_of_origin=[3, 4], tier_of_impact=0,
        anchor_nodes=["T3_API_India_A", "T3_API_China_B", "T0_MOPH_Hospital_A"],
        propagation_path="COVID-19 export restrictions India/China → T3 API import shortfall → T0 hospital dispensary",
        final_severity_label="H", final_severity_crisp=0.78,
        arm="prospective", sub_context="Thailand",
        primary_sources=["Thai FDA Drug Control Division", "WHO SEARO"],
        notes="Grounds Thailand sub-graph; negligible LLM memorisation risk.",
    ),
    DisruptionCase(
        "P02", "Post-Cutoff Prospective Case 2", "2025",
        tier_of_origin=[2], tier_of_impact=0,
        anchor_nodes=["T2_Teva", "T1_NHS_Supply_Chain"],
        propagation_path="TBD — rolling capture from MHRA/FDA/EMA shortage feeds",
        final_severity_label="M", final_severity_crisp=0.50,
        arm="prospective", sub_context="UK",
        primary_sources=[],
        notes="Placeholder; populated from live feed post-LLM-cutoff.",
    ),
    DisruptionCase(
        "P03", "Post-Cutoff Prospective Case 3", "2025",
        tier_of_origin=[2], tier_of_impact=0,
        anchor_nodes=["T2_GPO_Manufacturer", "T0_MOPH_Hospital_B"],
        propagation_path="TBD — rolling capture from Thai FDA / MOPH procurement alerts",
        final_severity_label="M", final_severity_crisp=0.50,
        arm="prospective", sub_context="Thailand",
        primary_sources=[],
        notes="Placeholder; populated from Thai FDA shortage feed.",
    ),
]

CASE_INDEX: dict[str, DisruptionCase] = {c.case_id: c for c in CASE_BOOK}


def get_retrospective_cases() -> list[DisruptionCase]:
    return [c for c in CASE_BOOK if c.arm == "retrospective"]


def get_prospective_cases() -> list[DisruptionCase]:
    return [c for c in CASE_BOOK if c.arm == "prospective"]


def get_multitier_cases() -> list[DisruptionCase]:
    return [c for c in CASE_BOOK if any(t >= 2 for t in c.tier_of_origin)]
