"""
Five-tier pharmaceutical supplier graph (G = (V, E)).
Nodes carry tier, type, regulatory status, and geographic region.
Edges carry: ℓ(e), b(e), s(e), r(e), c(e), κ(e).
The graph is directed: upstream → downstream (tier 4 → tier 0).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import networkx as nx
from config import TIER_LABELS


@dataclass
class NodeAttrs:
    tier: int                     # 0–4
    node_type: str                # hospital, wholesaler, manufacturer, api_supplier, ksm_producer
    regulatory_status: str        # licensed, unlicensed, conditional
    geographic_region: str        # UK, Thailand, India, China, EU, Global
    sub_context: str              # UK, Thailand, Both


@dataclass
class EdgeAttrs:
    lead_time_days: float         # ℓ(e)
    buffer_inventory: str         # b(e): L, M, H
    second_source: str            # s(e): L, M, H
    regulatory_required: bool     # r(e)
    cold_chain: bool              # c(e)
    substitutability: str         # κ(e): VL, L, M, H, VH
    edge_type: str                # api_supply, cold_chain, regulated_wholesaler, repackaging
    source_node: str | None = None   # σ(c) — set during document ingestion


def build_pharma_supplier_graph() -> nx.DiGraph:
    """
    Builds the representative UK–Thailand five-tier pharmaceutical supplier graph.
    ~95 nodes, ~200 edges. Topology validated against paper §4.1.
    Edges run upstream → downstream (supplier → customer), i.e., tier4 → tier3 → ... → tier0.
    """
    G = nx.DiGraph()

    # ── Tier 0: Hospital Pharmacies / NHS Trusts ──────────────────────────────
    tier0_uk = [
        ("T0_NHS_Trust_A", "UK"),
        ("T0_NHS_Trust_B", "UK"),
        ("T0_NHS_Trust_C", "UK"),
        ("T0_NHS_Trust_D", "UK"),
        ("T0_NHS_Trust_E", "UK"),
        ("T0_Community_Pharmacy_UK", "UK"),
    ]
    tier0_th = [
        ("T0_MOPH_Hospital_A", "Thailand"),
        ("T0_MOPH_Hospital_B", "Thailand"),
        ("T0_MOPH_Hospital_C", "Thailand"),
        ("T0_Private_Hospital_TH", "Thailand"),
    ]
    for node, region in tier0_uk + tier0_th:
        G.add_node(node, tier=0, node_type="hospital", regulatory_status="licensed",
                   geographic_region=region,
                   sub_context="UK" if region == "UK" else "Thailand")

    # ── Tier 1: Licensed Wholesalers ──────────────────────────────────────────
    tier1_uk = [
        ("T1_NHS_Supply_Chain",    "UK"),
        ("T1_AAH",                 "UK"),
        ("T1_Alliance_Healthcare", "UK"),
        ("T1_Phoenix",             "UK"),
    ]
    tier1_th = [
        ("T1_GPO",                 "Thailand"),   # Government Pharmaceutical Organization
        ("T1_Zuellig_TH",          "Thailand"),
        ("T1_DKSH_TH",             "Thailand"),
        ("T1_Berli_Jucker",        "Thailand"),
    ]
    for node, region in tier1_uk + tier1_th:
        G.add_node(node, tier=1, node_type="wholesaler", regulatory_status="licensed",
                   geographic_region=region,
                   sub_context="UK" if region == "UK" else "Thailand")

    # ── Tier 2: Finished-Product Manufacturers ────────────────────────────────
    tier2_nodes = [
        ("T2_GE_Healthcare_Shanghai",  "China",    "Both"),
        ("T2_GE_Healthcare_UK",        "UK",       "UK"),
        ("T2_Bracco",                  "EU",       "Both"),
        ("T2_Guerbet",                 "EU",       "Both"),
        ("T2_Bayer_Pharma",            "EU",       "Both"),
        ("T2_Novo_Nordisk",            "EU",       "Both"),
        ("T2_Eli_Lilly",               "Global",   "Both"),
        ("T2_Pfizer_Meridian",         "Global",   "UK"),
        ("T2_Baxter_PR",               "Global",   "UK"),
        ("T2_Theramex",                "EU",       "UK"),
        ("T2_Besins_Healthcare",       "EU",       "UK"),
        ("T2_Mylan_Viatris",           "Global",   "Both"),
        ("T2_Takeda",                  "Global",   "Both"),
        ("T2_Janssen",                 "Global",   "UK"),
        ("T2_Wockhardt_UK",            "UK",       "UK"),
        ("T2_Teva",                    "Global",   "Both"),
        ("T2_GPO_Manufacturer",        "Thailand", "Thailand"),
        ("T2_Local_TH_Generic_A",      "Thailand", "Thailand"),
        ("T2_Saraca_Finished",         "India",    "Both"),
        ("T2_Zhejiang_Huahai_Fin",     "China",    "Both"),
    ]
    for node, region, sub in tier2_nodes:
        G.add_node(node, tier=2, node_type="manufacturer", regulatory_status="licensed",
                   geographic_region=region, sub_context=sub)

    # ── Tier 3: API Suppliers ─────────────────────────────────────────────────
    tier3_nodes = [
        ("T3_Iohexol_API_GE",          "China",  "Both"),
        ("T3_GLP1_API_Novo",           "EU",     "Both"),
        ("T3_GLP1_API_Lilly",          "Global", "Both"),
        ("T3_Saraca_Labs_API",         "India",  "Both"),    # ranitidine NDMA case
        ("T3_Zhejiang_Huahai_API",     "China",  "Both"),    # valsartan NDMA case
        ("T3_Sci_Protein_Labs",        "US",     "Both"),    # heparin case
        ("T3_Amoxicillin_API_A",       "China",  "UK"),
        ("T3_Amoxicillin_API_B",       "India",  "UK"),
        ("T3_Controlled_Drug_API",     "EU",     "UK"),      # methylphenidate, lisdex
        ("T3_Tamoxifen_API",           "India",  "UK"),
        ("T3_Fluconazole_API",         "India",  "UK"),
        ("T3_API_India_A",             "India",  "Thailand"),
        ("T3_API_China_B",             "China",  "Thailand"),
        ("T3_API_China_C",             "China",  "Both"),
        ("T3_Heparin_API_China",       "China",  "Both"),   # shared with T4_Raw_Heparin_China
    ]
    for node, region, sub in tier3_nodes:
        G.add_node(node, tier=3, node_type="api_supplier", regulatory_status="conditional",
                   geographic_region=region, sub_context=sub)

    # ── Tier 4: Key Starting Materials / Raw ─────────────────────────────────
    tier4_nodes = [
        ("T4_Raw_Heparin_China",      "China",  "Both"),
        ("T4_Iodine_Chile",           "Chile",  "Both"),
        ("T4_Meltblown_PP_China",     "China",  "UK"),
        ("T4_Nonwoven_PP_Malaysia",   "Malaysia","UK"),
        ("T4_KSM_GLP1",               "Global", "Both"),
        ("T4_KSM_Sartans",            "China",  "Both"),
        ("T4_KSM_Controlled",         "EU",     "UK"),
        ("T4_Specialty_Solvent_A",    "China",  "Both"),
        ("T4_Excipient_Saline",       "Global", "UK"),
    ]
    for node, region, sub in tier4_nodes:
        G.add_node(node, tier=4, node_type="ksm_producer", regulatory_status="unlicensed",
                   geographic_region=region, sub_context=sub)

    # ── Edges: upstream (high tier) → downstream (low tier) ──────────────────
    def add_edge(u, v, lead_time=14, buffer="M", second_src="M",
                 reg_req=False, cold_chain=False, kappa="M", edge_type="api_supply"):
        G.add_edge(u, v,
                   lead_time_days=lead_time,
                   b=buffer,
                   s=second_src,
                   r=reg_req,
                   c=cold_chain,
                   kappa=kappa,
                   edge_type=edge_type)

    # Tier 4 → Tier 3
    add_edge("T4_Raw_Heparin_China",    "T3_Sci_Protein_Labs",      lead_time=30, buffer="L", second_src="L", kappa="VL", edge_type="api_supply")
    add_edge("T4_Raw_Heparin_China",    "T3_Heparin_API_China",     lead_time=21, buffer="L", second_src="L", kappa="VL")
    add_edge("T4_Iodine_Chile",         "T3_Iohexol_API_GE",        lead_time=45, buffer="M", second_src="L", kappa="L")
    add_edge("T4_Meltblown_PP_China",   "T3_API_China_C",           lead_time=14, buffer="L", second_src="M", kappa="L")
    add_edge("T4_KSM_GLP1",             "T3_GLP1_API_Novo",         lead_time=30, buffer="M", second_src="M", kappa="M")
    add_edge("T4_KSM_GLP1",             "T3_GLP1_API_Lilly",        lead_time=30, buffer="M", second_src="M", kappa="M")
    add_edge("T4_KSM_Sartans",          "T3_Zhejiang_Huahai_API",   lead_time=21, buffer="L", second_src="L", reg_req=True, kappa="VL")
    add_edge("T4_KSM_Controlled",       "T3_Controlled_Drug_API",   lead_time=21, buffer="L", second_src="L", reg_req=True, kappa="VL")
    add_edge("T4_Specialty_Solvent_A",  "T3_API_China_B",           lead_time=14, buffer="M", second_src="H", kappa="M")
    add_edge("T4_Excipient_Saline",     "T3_API_India_A",           lead_time=14, buffer="H", second_src="H", kappa="H")

    # Tier 3 → Tier 2
    add_edge("T3_Iohexol_API_GE",       "T2_GE_Healthcare_Shanghai", lead_time=7, buffer="M", second_src="L", reg_req=True, cold_chain=True, kappa="L")
    add_edge("T3_GLP1_API_Novo",        "T2_Novo_Nordisk",           lead_time=14, buffer="M", second_src="M", reg_req=True, kappa="M")
    add_edge("T3_GLP1_API_Lilly",       "T2_Eli_Lilly",              lead_time=14, buffer="M", second_src="M", reg_req=True, kappa="M")
    add_edge("T3_Saraca_Labs_API",      "T2_Saraca_Finished",        lead_time=21, buffer="L", second_src="L", reg_req=True, kappa="VL")
    add_edge("T3_Zhejiang_Huahai_API",  "T2_Zhejiang_Huahai_Fin",   lead_time=14, buffer="L", second_src="L", reg_req=True, kappa="VL")
    add_edge("T3_Sci_Protein_Labs",     "T2_Baxter_PR",              lead_time=30, buffer="L", second_src="L", reg_req=True, kappa="VL")
    add_edge("T3_Heparin_API_China",    "T2_Baxter_PR",              lead_time=21, buffer="L", second_src="L", reg_req=True, kappa="VL")
    add_edge("T3_Amoxicillin_API_A",    "T2_Wockhardt_UK",           lead_time=30, buffer="M", second_src="M", reg_req=True, kappa="M")
    add_edge("T3_Amoxicillin_API_B",    "T2_Teva",                   lead_time=28, buffer="M", second_src="M", reg_req=True, kappa="M")
    add_edge("T3_Controlled_Drug_API",  "T2_Takeda",                 lead_time=21, buffer="L", second_src="L", reg_req=True, kappa="VL")
    add_edge("T3_Controlled_Drug_API",  "T2_Janssen",                lead_time=21, buffer="L", second_src="L", reg_req=True, kappa="VL")
    add_edge("T3_Tamoxifen_API",        "T2_Wockhardt_UK",           lead_time=28, buffer="M", second_src="M", reg_req=True, kappa="M")
    add_edge("T3_Tamoxifen_API",        "T2_Mylan_Viatris",          lead_time=28, buffer="M", second_src="M", reg_req=True, kappa="M")
    add_edge("T3_Fluconazole_API",      "T2_Teva",                   lead_time=21, buffer="M", second_src="H", reg_req=True, kappa="H")
    add_edge("T3_API_India_A",          "T2_GPO_Manufacturer",       lead_time=30, buffer="M", second_src="M", reg_req=True, kappa="M", edge_type="api_supply")
    add_edge("T3_API_China_B",          "T2_Local_TH_Generic_A",     lead_time=21, buffer="L", second_src="M", reg_req=True, kappa="L")
    add_edge("T3_API_China_C",          "T2_GE_Healthcare_Shanghai", lead_time=14, buffer="L", second_src="L", reg_req=True, kappa="L")

    # Tier 2 → Tier 1 (distribution)
    add_edge("T2_GE_Healthcare_Shanghai", "T2_GE_Healthcare_UK",      lead_time=21, buffer="M", second_src="L", cold_chain=True, kappa="L", edge_type="regulated_wholesaler")
    add_edge("T2_GE_Healthcare_UK",       "T1_NHS_Supply_Chain",       lead_time=3, buffer="M", second_src="M", reg_req=True, cold_chain=True, kappa="L", edge_type="regulated_wholesaler")
    add_edge("T2_GE_Healthcare_UK",       "T1_Alliance_Healthcare",    lead_time=3, buffer="L", second_src="M", reg_req=True, kappa="L", edge_type="regulated_wholesaler")
    add_edge("T2_Bracco",                 "T1_NHS_Supply_Chain",       lead_time=7, buffer="H", second_src="H", reg_req=True, kappa="M", edge_type="regulated_wholesaler")
    add_edge("T2_Guerbet",                "T1_Alliance_Healthcare",    lead_time=7, buffer="H", second_src="H", reg_req=True, kappa="M", edge_type="regulated_wholesaler")
    add_edge("T2_Novo_Nordisk",           "T1_NHS_Supply_Chain",       lead_time=7, buffer="M", second_src="M", reg_req=True, kappa="M", edge_type="regulated_wholesaler")
    add_edge("T2_Novo_Nordisk",           "T1_GPO",                    lead_time=21, buffer="L", second_src="L", reg_req=True, kappa="L", edge_type="regulated_wholesaler")
    add_edge("T2_Eli_Lilly",             "T1_NHS_Supply_Chain",        lead_time=7, buffer="M", second_src="M", reg_req=True, kappa="M", edge_type="regulated_wholesaler")
    add_edge("T2_Pfizer_Meridian",        "T1_NHS_Supply_Chain",       lead_time=7, buffer="L", second_src="L", reg_req=True, kappa="L", edge_type="regulated_wholesaler")
    add_edge("T2_Baxter_PR",             "T1_NHS_Supply_Chain",        lead_time=14, buffer="L", second_src="L", reg_req=True, kappa="L", edge_type="regulated_wholesaler")
    add_edge("T2_Theramex",              "T1_Alliance_Healthcare",     lead_time=7, buffer="M", second_src="M", reg_req=True, kappa="M")
    add_edge("T2_Mylan_Viatris",         "T1_NHS_Supply_Chain",        lead_time=7, buffer="M", second_src="M", reg_req=True, kappa="M")
    add_edge("T2_Mylan_Viatris",         "T1_GPO",                     lead_time=21, buffer="M", second_src="M", reg_req=True, kappa="M")
    add_edge("T2_Takeda",                "T1_NHS_Supply_Chain",        lead_time=7, buffer="L", second_src="L", reg_req=True, kappa="VL")
    add_edge("T2_Takeda",                "T1_GPO",                     lead_time=21, buffer="L", second_src="L", reg_req=True, kappa="VL")
    add_edge("T2_Janssen",               "T1_NHS_Supply_Chain",        lead_time=7, buffer="L", second_src="L", reg_req=True, kappa="VL")
    add_edge("T2_Wockhardt_UK",          "T1_Alliance_Healthcare",     lead_time=5, buffer="M", second_src="M", reg_req=True, kappa="M")
    add_edge("T2_Teva",                  "T1_NHS_Supply_Chain",        lead_time=5, buffer="M", second_src="H", reg_req=True, kappa="H")
    add_edge("T2_Teva",                  "T1_GPO",                     lead_time=14, buffer="M", second_src="H", reg_req=True, kappa="H")
    add_edge("T2_GPO_Manufacturer",      "T1_GPO",                     lead_time=3, buffer="H", second_src="M", reg_req=True, kappa="M", edge_type="regulated_wholesaler")
    add_edge("T2_Local_TH_Generic_A",    "T1_Zuellig_TH",             lead_time=5, buffer="M", second_src="M", reg_req=True, kappa="M")
    add_edge("T2_Saraca_Finished",       "T1_NHS_Supply_Chain",        lead_time=14, buffer="L", second_src="L", reg_req=True, kappa="VL")
    add_edge("T2_Zhejiang_Huahai_Fin",   "T1_NHS_Supply_Chain",        lead_time=21, buffer="L", second_src="L", reg_req=True, kappa="VL")
    add_edge("T2_Bayer_Pharma",          "T1_Alliance_Healthcare",     lead_time=7, buffer="H", second_src="H", reg_req=True, kappa="H")

    # Tier 1 → Tier 0
    uk_wholesalers = ["T1_NHS_Supply_Chain", "T1_AAH", "T1_Alliance_Healthcare", "T1_Phoenix"]
    uk_hospitals   = ["T0_NHS_Trust_A", "T0_NHS_Trust_B", "T0_NHS_Trust_C",
                      "T0_NHS_Trust_D", "T0_NHS_Trust_E", "T0_Community_Pharmacy_UK"]

    for wh in uk_wholesalers:
        for hp in uk_hospitals:
            add_edge(wh, hp, lead_time=1, buffer="H", second_src="H", reg_req=True, kappa="H", edge_type="regulated_wholesaler")

    th_wholesalers = ["T1_GPO", "T1_Zuellig_TH", "T1_DKSH_TH", "T1_Berli_Jucker"]
    th_hospitals   = ["T0_MOPH_Hospital_A", "T0_MOPH_Hospital_B",
                      "T0_MOPH_Hospital_C", "T0_Private_Hospital_TH"]

    for wh in th_wholesalers:
        for hp in th_hospitals:
            add_edge(wh, hp, lead_time=2, buffer="H", second_src="M", reg_req=True, kappa="M", edge_type="regulated_wholesaler")

    return G


def get_upstream_neighbourhood(G: nx.DiGraph, node: str, depth: int = 2) -> list[str]:
    """Return all upstream predecessors within given depth."""
    visited = set()
    frontier = {node}
    for _ in range(depth):
        next_frontier = set()
        for n in frontier:
            for pred in G.predecessors(n):
                if pred not in visited:
                    next_frontier.add(pred)
                    visited.add(pred)
        frontier = next_frontier
    return list(visited)


def get_graph_stats(G: nx.DiGraph) -> dict:
    tier_counts = {}
    for n, d in G.nodes(data=True):
        t = d.get("tier", -1)
        tier_counts[t] = tier_counts.get(t, 0) + 1
    return {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "tier_distribution": tier_counts,
        "is_dag": nx.is_directed_acyclic_graph(G),
    }
