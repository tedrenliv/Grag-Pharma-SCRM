"""
Flask API server for the G-RAG Pharmaceutical SCRM dashboard.
Serves the dashboard HTML and exposes pipeline endpoints.

Usage:
    cd C:/RAGextend/Codebase/frontend
    python app.py

Endpoints:
    GET  /                  → dashboard.html
    GET  /api/graph         → graph nodes + edges + stats
    GET  /api/factors       → list of all risk factors
    POST /api/run           → run full G-RAG pipeline
    GET  /api/evaluate      → run H1–H5 hypothesis tests (if data loaded)
"""
import sys
import json
from pathlib import Path
from flask import Flask, render_template_string, request, jsonify, send_from_directory

# Add codebase root to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from config import VARIANT_CONFIG
from graph.supplier_graph import build_pharma_supplier_graph, get_graph_stats
from data.risk_factors import RISK_FACTOR_INDEX, RISK_FACTORS
from retrieval.vector_store import VectorStore
from pipeline.ingestion import build_vector_store

app = Flask(__name__, template_folder='.')

STORE_PATH = ROOT / "data" / "vector_store"

# ── Lazy-loaded singletons ─────────────────────────────────────────────────────

_G = None
_store = None

def get_graph():
    global _G
    if _G is None:
        _G = build_pharma_supplier_graph()
    return _G

def get_store():
    global _store
    if _store is None:
        if (STORE_PATH / "index.faiss").exists():
            _store = VectorStore.load(STORE_PATH)
        else:
            print("Vector store not found — building (this may take a minute)...")
            _store = build_vector_store(save_path=STORE_PATH, show_progress=True)
    return _store


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    html_path = Path(__file__).parent / 'dashboard.html'
    return html_path.read_text(encoding='utf-8')


@app.route('/api/graph')
def api_graph():
    G = get_graph()
    stats = get_graph_stats(G)
    nodes = [
        {
            'id': n,
            'tier': G.nodes[n].get('tier', -1),
            'node_type': G.nodes[n].get('node_type', ''),
            'geographic_region': G.nodes[n].get('geographic_region', ''),
            'regulatory_status': G.nodes[n].get('regulatory_status', ''),
            'sub_context': G.nodes[n].get('sub_context', 'Both'),
        }
        for n in G.nodes()
    ]
    edges = [
        {
            'source': u, 'target': v,
            'edge_type':       G.edges[u, v].get('edge_type', ''),
            'lead_time_days':  G.edges[u, v].get('lead_time_days', 0),
            'b':               G.edges[u, v].get('b', 'M'),
            's':               G.edges[u, v].get('s', 'L'),
            'r':               G.edges[u, v].get('r', False),
        }
        for u, v in G.edges()
    ]
    return jsonify({'nodes': nodes, 'edges': edges, 'stats': stats})


@app.route('/api/factors')
def api_factors():
    return jsonify([
        {
            'factor_id':             rf.factor_id,
            'name':                  rf.name,
            'description':           rf.description,
            'anchor_nodes':          rf.anchor_nodes,
            'category':              rf.category,
            'is_multitier':          rf.is_multitier,
            'evidence_tier_signature': rf.evidence_tier_signature,
        }
        for rf in RISK_FACTORS
    ])


@app.route('/api/run', methods=['POST'])
def api_run():
    data       = request.get_json(force=True)
    factor_id  = data.get('factor_id',  'MT-03')
    anchor     = data.get('anchor_node', 'T2_GE_Healthcare_Shanghai')
    variant    = data.get('variant',    'V3')
    sub_ctx    = data.get('sub_context','Both')

    if variant not in VARIANT_CONFIG:
        return jsonify({'error': f'Unknown variant: {variant}. Choose from {list(VARIANT_CONFIG)}'}), 400

    rf = RISK_FACTOR_INDEX.get(factor_id)
    if rf is None:
        return jsonify({'error': f'Unknown factor: {factor_id}'}), 404

    G     = get_graph()
    store = get_store()

    from pipeline.pipeline import GRAGPipeline
    pipeline = GRAGPipeline(store, G, variant=variant)
    result   = pipeline.run(rf, anchor_node=anchor, sub_context=sub_ctx)

    bpa_dict = result.combined_bpa.to_dict()
    belief_plaus = {}
    for label in ('VL', 'L', 'M', 'H', 'VH'):
        fs = frozenset([label])
        belief_plaus[label] = {
            'bel': round(result.combined_bpa.belief(fs), 4),
            'pl':  round(result.combined_bpa.plausibility(fs), 4),
        }

    return jsonify({
        'final_label':    result.final_label,
        'final_crisp':    round(result.final_crisp, 4),
        'risk_priority':  result.risk_priority,
        'combined_bpa':   bpa_dict,
        'belief_plaus':   belief_plaus,
        'interval_width': round(result.combined_bpa.interval_width(), 4),
        'skill_trace':    result.skill_trace,
    })


@app.route('/api/evaluate', methods=['GET'])
def api_evaluate():
    """Quick sanity evaluation — returns graph stats, DS test, PPR top-5."""
    from dempster_shafer.bpa import BPA
    from dempster_shafer.combination import dempster_combine
    from graph.proximity import personalized_pagerank

    G    = get_graph()
    stats = get_graph_stats(G)

    m1 = BPA.from_label('H', certainty=0.70)
    m2 = BPA.from_label('H', certainty=0.60)
    ds_combined = dempster_combine(m1, m2).to_dict()

    ppr = personalized_pagerank(G, 'T0_NHS_Trust_A')
    top5 = sorted(ppr.items(), key=lambda x: -x[1])[:5]

    return jsonify({
        'graph_stats':  stats,
        'ds_test':      ds_combined,
        'ppr_top5_from_T0_NHS_Trust_A': top5,
    })


# ── CORS (for dev) ─────────────────────────────────────────────────────────────

@app.after_request
def add_cors(response):
    response.headers['Access-Control-Allow-Origin']  = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    response.headers['Access-Control-Allow-Methods'] = 'GET,POST,OPTIONS'
    return response


if __name__ == '__main__':
    print("=" * 60)
    print("G-RAG Pharmaceutical SCRM Dashboard")
    print("=" * 60)
    print(f"  Dashboard:  http://localhost:5000/")
    print(f"  API graph:  http://localhost:5000/api/graph")
    print(f"  API run:    POST http://localhost:5000/api/run")
    print(f"  Codebase:   {ROOT}")
    print("=" * 60)
    print("Pre-loading graph...")
    get_graph()
    print("Ready. Starting Flask server...")
    app.run(debug=True, port=5000, host='0.0.0.0')
