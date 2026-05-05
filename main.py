"""
G-RAG Pharmaceutical SCRM System — Main Entry Point.

Usage examples:
  python main.py --demo                        # run demo on iodinated contrast media case
  python main.py --variant V3 --factor MT-02  # assess a specific risk factor
  python main.py --build-store                 # build and save vector store
  python main.py --evaluate                    # run evaluation pipeline (loads existing store)
"""
import argparse
import json
import sys
from pathlib import Path

# Ensure codebase root is on path
sys.path.insert(0, str(Path(__file__).parent))

from config import VARIANT_CONFIG, DATA_DIR
from graph.supplier_graph import build_pharma_supplier_graph, get_graph_stats
from data.risk_factors import RISK_FACTOR_INDEX, RISK_FACTORS
from data.case_book import CASE_INDEX
from pipeline.ingestion import build_vector_store
from pipeline.pipeline import GRAGPipeline
from retrieval.vector_store import VectorStore


STORE_PATH = DATA_DIR / "vector_store"


def cmd_build_store(args):
    print("Building vector store from case book and risk taxonomy...")
    store = build_vector_store(show_progress=True, save_path=STORE_PATH)
    print(f"Vector store built: {len(store)} chunks indexed.")


def cmd_demo(args):
    """Run the iodinated contrast media (Case C02) worked example."""
    print("\n" + "="*70)
    print("G-RAG Demo: Iodinated Contrast Media 2022 (Section 6 of paper)")
    print("="*70)

    G = build_pharma_supplier_graph()
    stats = get_graph_stats(G)
    print(f"\nSupplier graph: {stats['nodes']} nodes, {stats['edges']} edges")
    print(f"Tier distribution: {stats['tier_distribution']}")
    print(f"Is DAG: {stats['is_dag']}")

    # Load or build vector store
    if (STORE_PATH / "index.faiss").exists():
        print("\nLoading existing vector store...")
        store = VectorStore.load(STORE_PATH)
    else:
        print("\nBuilding vector store (first run)...")
        store = build_vector_store(save_path=STORE_PATH)
    print(f"Vector store: {len(store)} chunks")

    # Risk factor: MT-03 (cold-chain chokepoint) anchored at GE Healthcare Shanghai
    rf = RISK_FACTOR_INDEX.get("MT-03")
    if rf is None:
        print("Risk factor MT-03 not found, using first available.")
        rf = RISK_FACTORS[0]

    variant = args.variant if hasattr(args, "variant") else "V3"

    print(f"\nRunning {variant} pipeline on: {rf.name}")
    print(f"Anchor nodes: {rf.anchor_nodes}")

    pipeline = GRAGPipeline(store, G, variant=variant)

    for anchor in rf.anchor_nodes[:1]:
        print(f"\n--- Anchor: {anchor} ---")
        result = pipeline.run(rf, anchor_node=anchor, sub_context="Both")

        print(f"Final label:     {result.final_label}")
        print(f"Final crisp:     {result.final_crisp:.3f}")
        print(f"Risk priority:   {result.risk_priority}")
        print(f"Combined BPA:    {result.combined_bpa.to_dict()}")
        print(f"Belief/Plaus interval width: {result.combined_bpa.interval_width():.3f}")

        print("\nSkill Trace summary:")
        for sk in result.skill_trace.get("skills", []):
            n_fired = sk.get("inference_result", {}).get("n_edges_fired", "-")
            depth = sk.get("inference_result", {}).get("propagation_depth", "-")
            print(f"  [{sk['skill_type']}] label={sk['inference_result'].get('label','?')} "
                  f"| facts={sk['n_facts_extracted']} | chunks={sk['n_chunks_retrieved']}"
                  + (f" | depth={depth} | edges={n_fired}" if sk['skill_type'] == 'CI' else ""))

    print("\nVariant comparison (without LLM calls — BPA structure only):")
    for v in ["V0", "V1", "V2", "V3"]:
        pl = GRAGPipeline(store, G, variant=v)
        r = pl.run(rf, anchor_node=rf.anchor_nodes[0])
        print(f"  {v}: label={r.final_label} crisp={r.final_crisp:.3f} "
              f"priority={r.risk_priority} "
              f"bp_width={r.combined_bpa.interval_width():.3f}")

    print("\nDemo complete.")


def cmd_assess(args):
    """Assess a single risk factor with the chosen variant."""
    factor_id = args.factor
    variant = args.variant

    rf = RISK_FACTOR_INDEX.get(factor_id)
    if rf is None:
        print(f"Unknown factor: {factor_id}. Available: {list(RISK_FACTOR_INDEX.keys())}")
        sys.exit(1)

    G = build_pharma_supplier_graph()

    if (STORE_PATH / "index.faiss").exists():
        store = VectorStore.load(STORE_PATH)
    else:
        store = build_vector_store(save_path=STORE_PATH)

    pipeline = GRAGPipeline(store, G, variant=variant)
    result = pipeline.run(rf)

    print(json.dumps(result.skill_trace, indent=2, default=str))


def cmd_evaluate(args):
    """Run full evaluation (loads empirical study data if available)."""
    try:
        from data.loader import load_empirical_tables
        tables = load_empirical_tables()
        if tables:
            print(f"Loaded empirical tables: {list(tables.keys())}")
        else:
            print("No empirical tables found — run run_empirical_study.py first.")
    except Exception as e:
        print(f"Could not load empirical tables: {e}")

    print("\nRunning graph and skill sanity checks...")
    G = build_pharma_supplier_graph()
    stats = get_graph_stats(G)
    print(f"Graph: {stats['nodes']} nodes, {stats['edges']} edges, DAG={stats['is_dag']}")

    from dempster_shafer.bpa import BPA, THETA
    from dempster_shafer.combination import dempster_combine
    m1 = BPA.from_label("H", certainty=0.70)
    m2 = BPA.from_label("H", certainty=0.60)
    combined = dempster_combine(m1, m2)
    print(f"DS combination test: m1⊕m2 = {combined.to_dict()}")

    from skills.ci_skill import CISkillEvaluator
    ev = CISkillEvaluator()
    mu = ev.compute_mu_att("T3_Iohexol_API_GE", "T2_GE_Healthcare_Shanghai",
                            {"r": True, "b": "L", "s": "L", "kappa": "L",
                             "lead_time_days": 7, "edge_type": "api_supply"},
                            "H", propagation_depth=2)
    print(f"CI Skill attenuation test (T3→T2, r=True, b=L, κ=L): μ_att={mu:.3f}")

    from graph.proximity import personalized_pagerank
    ppr = personalized_pagerank(G, "T0_NHS_Trust_A")
    top5 = sorted(ppr.items(), key=lambda x: -x[1])[:5]
    print(f"PPR from T0_NHS_Trust_A top-5: {top5}")


def main():
    parser = argparse.ArgumentParser(
        description="G-RAG Pharmaceutical SCRM System"
    )
    sub = parser.add_subparsers(dest="command")

    # --demo
    demo_p = sub.add_parser("demo", help="Run the iodinated contrast media worked example")
    demo_p.add_argument("--variant", default="V3", choices=list(VARIANT_CONFIG.keys()))

    # --assess
    assess_p = sub.add_parser("assess", help="Assess a risk factor")
    assess_p.add_argument("--factor", required=True, help="Risk factor ID (e.g. MT-03)")
    assess_p.add_argument("--variant", default="V3", choices=list(VARIANT_CONFIG.keys()))

    # --build-store
    sub.add_parser("build-store", help="Build FAISS vector store")

    # --evaluate
    sub.add_parser("evaluate", help="Run evaluation sanity checks")

    # Legacy flags for convenience
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--variant", default="V3")
    parser.add_argument("--factor", default=None)
    parser.add_argument("--build-store", action="store_true", dest="build_store")
    parser.add_argument("--evaluate", action="store_true")

    args = parser.parse_args()

    if args.command == "demo" or getattr(args, "demo", False):
        cmd_demo(args)
    elif args.command == "assess":
        cmd_assess(args)
    elif args.command == "build-store" or getattr(args, "build_store", False):
        cmd_build_store(args)
    elif args.command == "evaluate" or getattr(args, "evaluate", False):
        cmd_evaluate(args)
    else:
        # Default: run demo
        cmd_demo(args)


if __name__ == "__main__":
    main()
