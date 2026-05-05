"""
Pharmaceutical SCRM risk factor taxonomy.
Wang et al. (2023) 34-factor taxonomy extended with 8 multi-tier factors (§4.3).
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class RiskFactor:
    factor_id: str
    name: str
    description: str
    anchor_nodes: list[str]           # graph nodes this factor is anchored to
    evidence_tier_signature: list[int] # tiers needed for correct assessment
    category: str                      # internal_hospital, internal_network, external_network
    is_multitier: bool = False         # True for the 8 new factors


RISK_FACTORS: list[RiskFactor] = [
    # ── Original Wang et al. (2023) factors (examples) ───────────────────────
    RiskFactor("RF-01", "Demand forecasting accuracy",
               "Inaccuracy in predicting future medicine demand.",
               ["T0_NHS_Trust_A"], [0, 1], "internal_hospital"),
    RiskFactor("RF-02", "Inventory management capability",
               "Ability to manage stock levels and avoid stockouts.",
               ["T0_NHS_Trust_A", "T1_NHS_Supply_Chain"], [0, 1], "internal_hospital"),
    RiskFactor("RF-03", "Supplier relationship management",
               "Quality of relationships with tier-1 wholesalers.",
               ["T1_NHS_Supply_Chain", "T1_Alliance_Healthcare"], [0, 1], "internal_network"),
    RiskFactor("RF-04", "Contract compliance",
               "Adherence to supply agreements and regulatory obligations.",
               ["T1_NHS_Supply_Chain"], [0, 1], "internal_network"),
    RiskFactor("RF-05", "Transportation reliability",
               "Reliability of logistics between tiers.",
               ["T1_NHS_Supply_Chain", "T1_GPO"], [1, 2], "internal_network"),
    RiskFactor("RF-06", "Quality control failures",
               "Failure in GMP quality systems at manufacturer level.",
               ["T2_GE_Healthcare_UK", "T2_Wockhardt_UK"], [1, 2], "internal_network"),
    RiskFactor("RF-07", "Regulatory compliance",
               "Compliance with MHRA/EMA/TFDA regulatory requirements.",
               ["T2_GE_Healthcare_Shanghai", "T2_Saraca_Finished"], [2, 3], "internal_network"),
    RiskFactor("RF-08", "Natural disaster exposure",
               "Vulnerability to natural disasters at production sites.",
               ["T2_Baxter_PR", "T2_GE_Healthcare_Shanghai"], [2], "external_network"),
    RiskFactor("RF-09", "Geopolitical risk",
               "Political disruption affecting supply routes or manufacturing.",
               ["T3_API_China_B", "T3_Zhejiang_Huahai_API"], [3, 4], "external_network"),
    RiskFactor("RF-10", "Currency fluctuation",
               "Exchange rate changes affecting procurement costs.",
               ["T1_NHS_Supply_Chain", "T1_GPO"], [0, 1], "external_network"),
    RiskFactor("RF-11", "Pandemic/epidemic disruption",
               "Broad disruption from infectious-disease events.",
               ["T0_NHS_Trust_A", "T2_GE_Healthcare_Shanghai"], [0, 2, 3], "external_network"),
    RiskFactor("RF-12", "Information sharing quality",
               "Timeliness and accuracy of supply-chain information.",
               ["T1_NHS_Supply_Chain"], [0, 1], "internal_network"),
    RiskFactor("RF-13", "Lead-time variability",
               "Variability in delivery times from upstream suppliers.",
               ["T1_NHS_Supply_Chain", "T2_Teva"], [1, 2], "internal_network"),
    RiskFactor("RF-14", "Single-source dependency (tier-1)",
               "Reliance on a single wholesaler for a critical medicine.",
               ["T1_NHS_Supply_Chain"], [0, 1], "internal_network"),
    RiskFactor("RF-15", "Cold-chain integrity",
               "Maintaining temperature control across the supply chain.",
               ["T1_Alliance_Healthcare", "T2_GE_Healthcare_UK"], [1, 2], "internal_network"),
    RiskFactor("RF-16", "Finished-product manufacturing capacity",
               "Insufficient capacity at tier-2 manufacturers.",
               ["T2_Novo_Nordisk", "T2_Eli_Lilly", "T2_Theramex"], [2], "internal_network"),
    RiskFactor("RF-17", "Recall and product withdrawal risk",
               "Risk of regulatory recall affecting supply.",
               ["T2_Saraca_Finished", "T2_Zhejiang_Huahai_Fin"], [2, 3], "internal_network"),
    RiskFactor("RF-18", "Shortage notification lag",
               "Delay between shortage onset and formal notification.",
               ["T0_NHS_Trust_A", "T1_NHS_Supply_Chain"], [0, 1], "internal_hospital"),
    RiskFactor("RF-19", "Parallel trade and export restriction",
               "Diversion of medicines via parallel trade or export bans.",
               ["T1_AAH", "T1_Phoenix"], [1], "external_network"),
    RiskFactor("RF-20", "Demand surge (non-pandemic)",
               "Sudden increase in demand not caused by pandemic.",
               ["T0_Community_Pharmacy_UK"], [0, 1], "external_network"),

    # ── 8 multi-tier factors (§4.3) ───────────────────────────────────────────
    RiskFactor("MT-01", "API sourcing concentration",
               "Herfindahl-Hirschman Index over tier-3 API sources.",
               ["T3_Saraca_Labs_API", "T3_Zhejiang_Huahai_API", "T3_Heparin_API_China"],
               [2, 3], "internal_network", is_multitier=True),
    RiskFactor("MT-02", "Single-source excipient dependency",
               "Reliance on a single tier-4 excipient producer.",
               ["T4_Raw_Heparin_China", "T4_Iodine_Chile"],
               [3, 4], "internal_network", is_multitier=True),
    RiskFactor("MT-03", "Cold-chain chokepoint dependency",
               "Critical cold-chain dependency at tier-2/3 boundary.",
               ["T2_GE_Healthcare_Shanghai", "T3_Iohexol_API_GE"],
               [2, 3], "internal_network", is_multitier=True),
    RiskFactor("MT-04", "Generic-manufacturer concentration",
               "Market concentration among generic tier-2 manufacturers.",
               ["T2_Teva", "T2_Mylan_Viatris", "T2_Wockhardt_UK"],
               [1, 2], "internal_network", is_multitier=True),
    RiskFactor("MT-05", "Regulatory bottleneck",
               "Single licence-holder or jurisdiction-specific approval constraint.",
               ["T3_Controlled_Drug_API", "T2_Takeda"],
               [2, 3], "external_network", is_multitier=True),
    RiskFactor("MT-06", "Key starting material country-risk concentration",
               "Geographic concentration of tier-4 KSM production.",
               ["T4_Raw_Heparin_China", "T4_KSM_Sartans"],
               [3, 4], "external_network", is_multitier=True),
    RiskFactor("MT-07", "Repackaging step criticality",
               "Risk from parallel-trade or specials-manufacture repackaging.",
               ["T1_NHS_Supply_Chain", "T1_GPO"],
               [1, 2], "internal_network", is_multitier=True),
    RiskFactor("MT-08", "Cross-border logistics chokepoint",
               "Post-Brexit GB→NI or India→Thailand API import chokepoints.",
               ["T1_NHS_Supply_Chain", "T1_GPO", "T3_API_India_A"],
               [1, 2, 3], "external_network", is_multitier=True),
]

RISK_FACTOR_INDEX: dict[str, RiskFactor] = {rf.factor_id: rf for rf in RISK_FACTORS}


def get_multitier_factors() -> list[RiskFactor]:
    return [rf for rf in RISK_FACTORS if rf.is_multitier]


def get_factors_by_tier_signature(min_tier: int) -> list[RiskFactor]:
    return [rf for rf in RISK_FACTORS if any(t >= min_tier for t in rf.evidence_tier_signature)]
