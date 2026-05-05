"""
Central configuration for the G-RAG Pharmaceutical SCRM system.
All hyperparameters match the paper's default settings.
"""
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = Path("C:/RAGextend")

# ── Frame of discernment ──────────────────────────────────────────────────────
FRAME = ("VL", "L", "M", "H", "VH")          # Θ in the paper
FRAME_SET = frozenset(FRAME)

# ── Triangular fuzzy numbers for the 5-level linguistic scale ─────────────────
# (l, m, u) on [0, 1]; centroid-defuzzified values match Table in Wang et al.
TFN_SCALE = {
    "VL": (0.00, 0.00, 0.25),
    "L":  (0.00, 0.25, 0.50),
    "M":  (0.25, 0.50, 0.75),
    "H":  (0.50, 0.75, 1.00),
    "VH": (0.75, 1.00, 1.00),
}

# Centroid defuzzification mapping used in empirical study scripts
DEFUZZ_CRISP = {"VL": 0.125, "L": 0.375, "M": 0.500, "H": 0.750, "VH": 0.875}

# ── G-RAG retriever defaults (Eq. 1 weights) ─────────────────────────────────
# α + β + ω = 1; when β=ω=0 → reduces to flat semantic retrieval (V0)
ALPHA_DEFAULT = 0.60   # semantic similarity weight
BETA_DEFAULT  = 0.30   # graph-proximity weight
OMEGA_DEFAULT = 0.10   # freshness weight

# Graph proximity parameters
PPR_DAMPING   = 0.85   # d in personalised PageRank (1-d = restart probability)
EXP_LAMBDA    = 0.50   # λ in exponential shortest-path decay
PROXIMITY_DEFAULT_UNATTRIBUTED = 0.10   # ρ_⊥ for chunks with σ(c)=⊥

# ── Supplier graph tiers ──────────────────────────────────────────────────────
TIER_LABELS = {
    0: "Hospital/Pharmacy",
    1: "Licensed Wholesaler",
    2: "Finished-Product Manufacturer",
    3: "API Supplier",
    4: "Key Starting Material Producer",
}

# ── Cascade propagation ───────────────────────────────────────────────────────
CASCADE_DEPTH_BUDGET = 4          # K — defaults to supplier-graph diameter
CASCADE_CONVERGENCE_EPS = 1e-4    # ε — L1 convergence threshold

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K = 10                        # top-k chunks per query
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # sentence-transformers model

# ── LLM ──────────────────────────────────────────────────────────────────────
LLM_MODEL = "claude-sonnet-4-6"   # Claude model for extraction
LLM_TEMPERATURE = 0.0             # deterministic extraction
LLM_MAX_TOKENS = 2048

# ── Skill decision types ──────────────────────────────────────────────────────
SKILL_TYPES = ("LA", "IA", "VA", "ME", "RP", "CI")

# ── Evaluation ────────────────────────────────────────────────────────────────
N_BOOTSTRAP = 10_000
ALPHA_FAMILYWISE = 0.05           # family-wise alpha for Holm-Bonferroni
NI_MARGIN_SKILL_TRACE = -0.5      # H4 non-inferiority margin
TOST_MARGIN_PCT = 0.15            # H5 ±15% equivalence margin

# ── Expert panel groups ───────────────────────────────────────────────────────
EXPERT_GROUPS = {
    1: ("Academic_Research",         15),
    2: ("Hospital_Pharmacy",         42),
    3: ("Government_Procurement",    28),
    4: ("Regulatory_Specialists",    18),
    5: ("Industry_Distribution",     37),
}

# ── System variants ───────────────────────────────────────────────────────────
VARIANT_CONFIG = {
    "V0": {"grag": False, "ci_skill": False},  # flat retrieval + IA Skill
    "V1": {"grag": True,  "ci_skill": False},  # G-RAG + IA Skill
    "V2": {"grag": False, "ci_skill": True},   # flat retrieval + CI Skill
    "V3": {"grag": True,  "ci_skill": True},   # full system
}
