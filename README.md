# G-RAG Pharmaceutical SCRM System

**Graph-Conditioned Retrieval-Augmented Generation for Multi-Tier Risk Propagation in Pharmaceutical Supply Chains**

Developed by **Prof. Jun Ren**, Liverpool John Moores University (LJMU), 2025.

---

## Table of Contents

1. [Overview](#overview)
2. [User Guide](#user-guide)
   - [Prerequisites](#prerequisites)
   - [Installation](#installation)
   - [First Run](#first-run)
   - [Command-Line Interface](#command-line-interface)
   - [Dashboard (Web Interface)](#dashboard-web-interface)
3. [Developer's Notes](#developers-notes)
   - [Architecture](#architecture)
   - [Module Reference](#module-reference)
   - [Key Algorithms](#key-algorithms)
   - [System Variants](#system-variants)
   - [Configuration Reference](#configuration-reference)
   - [Extending the System](#extending-the-system)
   - [Known Limitations](#known-limitations)

---

## Overview

This codebase implements the G-RAG framework as described in the paper. It is a six-layer Skill-Enhanced RAG expert system for assessing pharmaceutical supply chain disruption risk, applied to a UK–Thailand empirical study context.

The system scores retrieved evidence using a composite retrieval function (Equation 1 of the paper):

```
score(c | q, r, G) = α · sim(q, c) + β · ρ(σ(c), v, G) + ω · φ(c, t)
```

where `ρ` is graph proximity computed via Personalised PageRank on the reversed supplier graph (Equation 2), and `φ` is an exponential freshness decay. Risk evidence is then processed through six domain Skills using Mamdani fuzzy inference and aggregated via Dempster-Shafer combination into a final risk profile.

Four variants are supported for ablation evaluation:

| Variant | Retrieval | CI Skill | Description |
|---------|-----------|----------|-------------|
| V0 | Flat (α=1) | No | Baseline — semantic retrieval + IA only |
| V1 | G-RAG | No | Graph-conditioned retrieval, no cascade |
| V2 | Flat (α=1) | Yes | Cascade Impact Skill, standard retrieval |
| V3 | G-RAG | Yes | Full system |

---

## User Guide

### Prerequisites

- Python 3.10 or later
- An Anthropic API key (required for live LLM extraction; demo mode runs without it)
- 4 GB RAM minimum (FAISS index + sentence-transformers model)
- Internet connection on first run (to download the embedding model)

### Installation

```powershell
# Clone or copy the codebase to C:\RAGextend\Codebase\
cd C:\RAGextend\Codebase

# Create a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

Set your Anthropic API key so the LLM extractor can call Claude:

```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```

To make the key permanent, add it to your user environment variables via System Properties → Environment Variables.

### First Run

The vector store must be built before the pipeline can run. This embeds all case book and risk taxonomy chunks using `sentence-transformers/all-MiniLM-L6-v2` and saves a FAISS index to disk. It takes approximately 30–60 seconds on first run and is skipped on all subsequent runs.

```powershell
python main.py build-store
```

You should see output like:

```
Building vector store from case book and risk taxonomy...
Embedding 312 document chunks...
Vector store saved to C:/RAGextend/data/vector_store
Vector store built: 312 chunks indexed.
```

### Command-Line Interface

**Run the worked demo** (iodinated contrast media case, MT-03, GE Healthcare Shanghai anchor, all four variants):

```powershell
python main.py demo
python main.py demo --variant V1     # run a specific variant
```

**Assess a specific risk factor:**

```powershell
python main.py assess --factor MT-03
python main.py assess --factor RF-05 --variant V2
```

Available factor IDs: `MT-01` through `MT-08` (multi-tier), `RF-01` through `RF-20` (standard).

The `assess` command prints the full Skill Trace as JSON, including per-skill evidence extraction results, Mamdani inference outputs, BPA masses, and cascade propagation depth.

**Run sanity evaluation checks:**

```powershell
python main.py evaluate
```

This verifies the graph structure, Dempster-Shafer combination, CI Skill attenuation, and Personalised PageRank output without requiring LLM calls.

### Dashboard (Web Interface)

The dashboard is a browser-based interface served by a Flask API. It connects to the full Python pipeline and supports all four variants interactively.

**Start the server:**

```powershell
cd C:\RAGextend\Codebase\frontend
python app.py
```

Open `http://localhost:5000/` in a browser.

**Dashboard panels:**

| Panel | What it shows |
|-------|---------------|
| **Risk Input** (left) | Factor selector, anchor node, sub-context (UK / Thailand / Both), variant comparison bar chart |
| **Supplier Network** (centre) | 5-tier supplier graph — click any node to set it as the anchor; upstream path from anchor is highlighted |
| **Risk Profile** (right) | Final risk label, crisp score, priority, Dempster-Shafer Belief/Plausibility bars for each linguistic level, DS conflict K, cascade depth indicator |
| **Skill Trace** (bottom-left) | Per-skill result row (badge, facts extracted, chunks retrieved, crisp score, mini-bar) revealing in sequence after each run |
| **H1–H5 Hypotheses** (bottom-right) | Hypothesis test values and Holm-Bonferroni decisions, populated after pipeline run |

**Demo mode vs. Live mode:**

The dashboard loads in **Demo mode** by default, using pre-baked MT-03 results. No API key or vector store is needed. To switch to live pipeline execution, click **CONNECT API** in the header. The button turns green when the Flask server responds successfully. If the connection fails, the dashboard falls back to demo mode automatically.

**Selecting the variant:**

Use the `V0 / V1 / V2 / V3` buttons in the header before clicking Run Pipeline. The variant comparison section in the left panel shows all four crisp scores side-by-side after the first run.

---

## Developer's Notes

### Architecture

The system is structured as six layers matching the paper's description:

```
Layer 1 — Document Ingestion        pipeline/ingestion.py
Layer 2 — G-RAG Retriever           retrieval/grag_retriever.py
Layer 3 — Skill-Routed Extraction   pipeline/skill_router.py, pipeline/llm_extractor.py
Layer 4 — Skill Repository          skills/, fuzzy/
Layer 5 — DS Aggregation            dempster_shafer/
Layer 6 — Output / Skill Trace      pipeline/pipeline.py (RiskAssessmentResult)
```

Control flow for a single `pipeline.run(risk_factor, anchor_node)` call:

1. `SkillRouter` determines which Skills apply to the risk factor and whether CI is active.
2. For each Skill, `SkillAwareQueryFormulator` builds a query with per-skill retrieval weights (CI gets the highest graph-proximity weight β=0.45).
3. `GRAGRetriever` scores a candidate pool of 5×TOP_K chunks using the composite score and returns the top-K.
4. `GroundedLLMExtractor` calls the Claude API with retrieved chunks as grounded context, extracting facts and a preliminary BPA estimate.
5. The Skill's `MamdaniEngine` fires Mamdani IF-THEN templates against extracted facts, producing a defuzzified crisp score and BPA.
6. For CI, `CISkillEvaluator` runs `cascade_propagate()` (Equations 4–5) starting from the anchor's upstream neighbourhood.
7. `ds_combine_sequence` combines all per-Skill BPAs into a single final BPA via Dempster's rule.
8. `RiskAssessmentResult.build_skill_trace()` assembles the Layer-6 output.

### Module Reference

```
config.py                   Central hyperparameters — all values match paper defaults.

data/
  risk_factors.py           RiskFactor dataclass; 28 factors (MT-01–08, RF-01–20).
  case_book.py              DisruptionCase dataclass; 16 retrospective + prospective cases.
  loader.py                 Excel loaders (expert survey, empirical tables), chunk builders.

fuzzy/
  tfn.py                    TFN dataclass — (l,m,u) arithmetic, centroid defuzz, label mapping.
  mamdani.py                MamdaniEngine — fires InferenceTemplates, weighted-centroid aggregation.
  fuzzification.py          Crisp edge/node attributes → linguistic labels (buffer, substitut-
                            ability, lead-time slack, regulatory status, cold-chain, second-source).

dempster_shafer/
  bpa.py                    BPA class — belief, plausibility, pignistic BetP, conflict factor.
  combination.py            Dempster's rule, sequential combination, local+upstream merge (Eq.4).
  propagation.py            attenuate_e() (Eq.5), cascade_propagate() with depth budget K and
                            convergence ε; returns (BPA, PropagationTrace).

graph/
  supplier_graph.py         Builds the 62-node, 91-edge directed supplier graph (T4→T0).
  proximity.py              personalized_pagerank() on reversed graph (Eq.2), exponential
                            shortest-path (Eq.3), get_proximity() dispatcher.

retrieval/
  embedder.py               Lazy singleton sentence-transformers model (all-MiniLM-L6-v2).
  vector_store.py           DocumentChunk dataclass; FAISS IndexFlatIP; save/load.
  grag_retriever.py         ScoredChunk; composite score (Eq.1); PPR cache per anchor.

pipeline/
  ingestion.py              build_vector_store() — embeds and indexes all document chunks.
  query_formulator.py       SkillAwareQueryFormulator — per-skill weight profiles and query text.
  llm_extractor.py          GroundedLLMExtractor — Claude API call, B.1/B.3 prompt templates.
  skill_router.py           SkillRouter — assigns Skills to risk factors; adds CI when applicable.
  pipeline.py               GRAGPipeline.run() — orchestrates all layers for one assessment.

skills/
  base.py                   Skill and SkillBenchmark dataclasses.
  ci_skill.py               CISkillEvaluator — builds S_CI, computes μ_att, calls cascade.
  skill_repository.py       SkillRepository — all six Skills (LA, IA, VA, ME, RP, CI).

evaluation/
  kpi.py                    Tier 1–4 KPI functions: recall@k, faithfulness, TOST, throughput.
  hypothesis_tests.py       H1–H5 tests; holm_bonferroni(); run_all_hypotheses().

utils/
  freshness.py              φ(c,t) — exponential decay by publication date.

frontend/
  dashboard.html            Single-file browser dashboard (demo + live modes).
  app.py                    Flask server — /api/graph, /api/factors, /api/run, /api/evaluate.
```

### Key Algorithms

#### G-RAG Composite Score (Equation 1)

Implemented in `retrieval/grag_retriever.py:GRAGRetriever.score_chunk()`.

```python
score = alpha * sim + beta * rho + omega * phi
```

`sim` is cosine similarity between query and chunk embeddings. `rho` is graph proximity (PPR or EXP). `phi` is the freshness weight from `utils/freshness.py`. The retriever pre-fetches 5×TOP_K candidates by semantic similarity alone, then re-ranks by composite score — this avoids computing PPR for the entire corpus.

PPR scores are cached per anchor node within a pipeline run. The first call computes PageRank on the reversed graph; all subsequent chunks with the same anchor re-use the cached dict.

#### Personalised PageRank (Equation 2)

Implemented in `graph/proximity.py:personalized_pagerank()`.

The graph edges run upstream → downstream (T4 → T0). To find which upstream nodes are structurally close to a T0 anchor, the graph is reversed before calling `nx.pagerank()`. The personalization vector places all mass on the anchor node; the stationary distribution then scores upstream suppliers by how reachable they are from the anchor via reversed walks.

This is the most important implementation detail in the codebase. Running PPR on the forward graph (without reversal) causes T0 sink nodes to receive PPR ≈ 1.0 while all upstream nodes score ≈ 0 — the opposite of what is needed.

#### Edge Attenuation (Equation 5)

Implemented in `dempster_shafer/propagation.py:attenuate_e()`.

```python
m_out = mu_att * m + (1 - mu_att) * m_vacuous
```

When `mu_att` is low (well-buffered edge), the output BPA is pushed toward the vacuous BPA (all mass on Θ — full ignorance). When `mu_att` is high (critical edge, no buffer), the upstream BPA propagates with little attenuation. `mu_att` is computed by `CISkillEvaluator.compute_mu_att()` by firing the CI Skill's Mamdani templates against edge attributes and mapping the linguistic output label to a scalar.

#### Cascade Propagation (Equation 4)

Implemented in `dempster_shafer/propagation.py:cascade_propagate()`.

Recursive BFS from the anchor node following incoming edges. At each node, the local IA BPA is combined with the attenuated BPAs of all upstream (inbound) predecessors using Dempster's rule. Visited nodes are tracked to prevent cycles. Iteration halts when either the depth budget K is exhausted or the L1 change in BPA mass falls below convergence threshold ε.

#### Dempster-Shafer Combination

Implemented in `dempster_shafer/combination.py:dempster_combine()`.

```
K = Σ  m1(A) · m2(B),   for all A ∩ B = ∅        (conflict factor)
m(C) = Σ m1(A) · m2(B) / (1 - K),  for A ∩ B = C  (combined mass)
```

When K ≥ 1.0 (complete conflict), combination is undefined. The implementation raises `ZeroDivisionError` in this case — callers should check `bpa.conflict_factor(other) < 1.0` before combining highly contradictory sources.

The pignistic probability BetP is used for defuzzification to a crisp score and for `most_likely_label()`. BetP distributes uncertain mass uniformly across the singleton hypotheses in each focal element weighted by element cardinality.

### System Variants

The variant is controlled by `VARIANT_CONFIG` in `config.py` and passed to `GRAGPipeline(store, G, variant=...)`.

| Setting | V0 | V1 | V2 | V3 |
|---------|----|----|----|-----|
| `grag` | False | True | False | True |
| `ci_skill` | False | False | True | True |

When `grag=False`, the retriever uses `flat_retriever()` (α=1, β=0, ω=0 — pure semantic similarity). When `ci_skill=False`, the CI Skill is omitted from the routing and the cascade propagation step is skipped entirely.

### Configuration Reference

All hyperparameters are centralised in `config.py`. Key values:

| Parameter | Default | Paper location |
|-----------|---------|---------------|
| `ALPHA_DEFAULT` | 0.60 | Eq. 1 weight α |
| `BETA_DEFAULT` | 0.30 | Eq. 1 weight β |
| `OMEGA_DEFAULT` | 0.10 | Eq. 1 weight ω |
| `PPR_DAMPING` | 0.85 | Eq. 2 damping d |
| `EXP_LAMBDA` | 0.50 | Eq. 3 decay λ |
| `PROXIMITY_DEFAULT_UNATTRIBUTED` | 0.10 | ρ_⊥ for σ(c)=⊥ |
| `CASCADE_DEPTH_BUDGET` | 4 | K in Eq. 4 |
| `CASCADE_CONVERGENCE_EPS` | 1e-4 | ε convergence |
| `TOP_K` | 10 | Chunks retrieved per skill query |
| `EMBEDDING_MODEL` | all-MiniLM-L6-v2 | §5.2 of paper |
| `LLM_MODEL` | claude-sonnet-4-6 | §5.2 of paper |

The CI Skill template weights (0.85, 0.70, 0.80, 0.65 for T_CI-1 through T_CI-4) are defined inside `skills/ci_skill.py:build_ci_skill()` and match Table 3 of the paper.

### Extending the System

**Adding a new risk factor:** Add a `RiskFactor` entry to `data/risk_factors.py`. Set `anchor_nodes` to the list of graph nodes that are structurally central to that risk, `evidence_tier_signature` to a tuple of tier integers where evidence should exist (e.g. `(2, 3, 4)` for upstream multi-tier), and `is_multitier=True` if cascade propagation is applicable.

**Adding a new case to the knowledge base:** Add a `DisruptionCase` entry to `data/case_book.py`. Then rebuild the vector store with `python main.py build-store`. The new case chunks will be automatically ingested and embedded.

**Ingesting external documents** (regulatory reports, shortage notices, press releases): Use `pipeline/ingestion.py:ingest_text_file()` to produce chunk dicts, then pass them as `extra_chunk_dicts` to `build_vector_store()`.

**Adding a new Skill:** Create a `Skill` instance in `skills/skill_repository.py` with decision type `tau`, patterns `P`, fuzzification config `F`, and Mamdani templates `T`. Register it in `SkillRepository`. Update `SkillRouter` to assign it to the appropriate risk factor categories.

**Tuning retrieval weights per skill:** Edit the `SKILL_WEIGHT_PROFILES` dict in `pipeline/query_formulator.py`. CI intentionally receives the highest β (0.45) to prioritise graph-proximate evidence for cascade analysis.

**Connecting to a different LLM:** Replace the Anthropic client in `pipeline/llm_extractor.py:GroundedLLMExtractor`. The extractor expects the model to return a JSON object with keys `extracted_facts` (list of strings), `belief_mass_pre` (dict mapping VL/L/M/H/VH to floats summing to ≤1), and `status` (string). No other part of the system is LLM-specific.

### Known Limitations

**No LLM call in demo / evaluate mode.** The `main.py evaluate` command and the dashboard's demo mode use pre-baked or heuristic BPAs rather than live LLM extraction. This is intentional for reproducibility without an API key, but means the Skill Trace scores in demo mode are illustrative rather than computed.

**FAISS index is not thread-safe for concurrent writes.** The Flask server is single-process by default (`app.run(debug=True)`). For concurrent use, switch to a production WSGI server (Gunicorn) with a single worker, or serialise write access to the store.

**Graph is static.** The supplier graph in `graph/supplier_graph.py` is hard-coded to the UK–Thailand iodinated contrast media supply chain used in the empirical study. Adapting it to a different drug or supply chain requires editing `build_pharma_supplier_graph()` directly.

**Dempster's rule is undefined at full conflict.** If two evidence sources are completely contradictory (K=1.0), the system raises `ZeroDivisionError`. In practice this does not occur with the current skill templates because each BPA retains at least 20% mass on the full frame Θ via the `certainty` parameter in `BPA.from_label()`.

**LLM extraction is non-deterministic in principle.** `LLM_TEMPERATURE=0.0` makes Claude's outputs deterministic for a given context, but the retrieved chunks may differ run-to-run if the vector store is rebuilt (due to floating-point variation in FAISS). Pin the embedding model version in `requirements.txt` for full reproducibility.

---

*Correspondence: Prof. Jun Ren, School of Computer Science and Mathematics, Liverpool John Moores University.*
