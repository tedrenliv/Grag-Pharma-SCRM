"""
G-RAG Retriever — implements Equation (1) composite scoring.

score(c | q, r, G) = α·sim(q,c) + β·ρ(σ(c), v, G) + ω·φ(c,t)

When β=ω=0 this reduces exactly to flat semantic retrieval (V0 baseline).
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date
import numpy as np
import networkx as nx

from retrieval.vector_store import VectorStore, DocumentChunk
from retrieval.embedder import embed_text, cosine_similarity
from graph.proximity import personalized_pagerank, exponential_shortest_path, get_proximity
from utils.freshness import freshness, parse_date
from config import (
    ALPHA_DEFAULT, BETA_DEFAULT, OMEGA_DEFAULT,
    PPR_DAMPING, EXP_LAMBDA, TOP_K, PROXIMITY_DEFAULT_UNATTRIBUTED,
)


@dataclass
class ScoredChunk:
    chunk: DocumentChunk
    composite_score: float
    semantic_score: float
    proximity_score: float
    freshness_score: float


class GRAGRetriever:
    """
    Layer-2 retriever with G-RAG composite scoring.
    Supports V0 (flat semantic), V1 (G-RAG), and the freshness term.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        G: nx.DiGraph,
        alpha: float = ALPHA_DEFAULT,
        beta: float = BETA_DEFAULT,
        omega: float = OMEGA_DEFAULT,
        proximity_method: str = "ppr",
        evaluation_date: date | None = None,
    ):
        assert abs(alpha + beta + omega - 1.0) < 1e-6, "α + β + ω must equal 1"
        self.store = vector_store
        self.G = G
        self.alpha = alpha
        self.beta = beta
        self.omega = omega
        self.proximity_method = proximity_method
        self.evaluation_date = evaluation_date or date.today()
        self._ppr_cache: dict[str, dict[str, float]] = {}

    def _get_proximity_scores(self, anchor_node: str) -> dict[str, float]:
        """Cache PPR/EXP scores per anchor node."""
        if anchor_node not in self._ppr_cache:
            if self.proximity_method == "ppr":
                self._ppr_cache[anchor_node] = personalized_pagerank(
                    self.G, anchor_node, PPR_DAMPING
                )
            else:
                self._ppr_cache[anchor_node] = exponential_shortest_path(
                    self.G, anchor_node, EXP_LAMBDA
                )
        return self._ppr_cache[anchor_node]

    def score_chunk(
        self,
        chunk: DocumentChunk,
        query_embedding: np.ndarray,
        chunk_embedding: np.ndarray,
        anchor_node: str,
        proximity_scores: dict[str, float],
    ) -> ScoredChunk:
        """Compute composite G-RAG score for a single chunk."""
        # sim(q, c) — dense semantic similarity
        sem = cosine_similarity(query_embedding, chunk_embedding)

        # ρ(σ(c), v, G) — graph proximity
        if self.beta > 0:
            prox = get_proximity(
                chunk.source_node, anchor_node, self.G,
                ppr_scores=proximity_scores if self.proximity_method == "ppr" else None,
                exp_scores=proximity_scores if self.proximity_method != "ppr" else None,
                method=self.proximity_method,
            )
        else:
            prox = 0.0

        # φ(c, t) — freshness
        if self.omega > 0:
            fresh = freshness(chunk.publication_date, self.evaluation_date)
        else:
            fresh = 0.0

        composite = self.alpha * sem + self.beta * prox + self.omega * fresh
        return ScoredChunk(chunk, composite, sem, prox, fresh)

    def retrieve(
        self,
        query: str,
        anchor_node: str,
        k: int = TOP_K,
        pre_filter: dict | None = None,
    ) -> list[ScoredChunk]:
        """
        Main retrieval method.
        1. Embed query.
        2. Get candidate pool via flat cosine search (expanded pool = 5k).
        3. Re-score with G-RAG composite.
        4. Return top-k by composite score.
        """
        query_emb = embed_text(query)
        proximity_scores = self._get_proximity_scores(anchor_node) if self.beta > 0 else {}

        # Candidate pool: 5× top-k via flat semantic search
        pool_size = min(len(self.store), max(k * 5, 50))
        raw_hits = self.store.search_raw(query_emb, k=pool_size)

        # Apply optional pre-filter (e.g., sub_context)
        if pre_filter:
            raw_hits = [
                (c, s) for c, s in raw_hits
                if all(getattr(c, fk, c.metadata.get(fk)) in fv
                       for fk, fv in pre_filter.items())
            ]

        if not raw_hits:
            return []

        # Re-score with G-RAG
        # Retrieve embeddings for candidate chunks
        all_chunks = self.store.get_all_chunks()
        chunk_id_to_idx = {c.chunk_id: i for i, c in enumerate(all_chunks)}
        store_embeddings = self.store._embeddings

        scored = []
        for chunk, _sem in raw_hits:
            idx = chunk_id_to_idx.get(chunk.chunk_id)
            if idx is None or store_embeddings is None:
                continue
            chunk_emb = store_embeddings[idx]
            sc = self.score_chunk(chunk, query_emb, chunk_emb, anchor_node, proximity_scores)
            scored.append(sc)

        scored.sort(key=lambda x: x.composite_score, reverse=True)
        return scored[:k]

    @classmethod
    def flat_retriever(cls, vector_store: VectorStore, G: nx.DiGraph) -> "GRAGRetriever":
        """Factory for V0 baseline (α=1, β=0, ω=0)."""
        return cls(vector_store, G, alpha=1.0, beta=0.0, omega=0.0)

    @classmethod
    def grag_retriever(cls, vector_store: VectorStore, G: nx.DiGraph,
                       beta: float = BETA_DEFAULT, omega: float = OMEGA_DEFAULT) -> "GRAGRetriever":
        """Factory for V1/V3 G-RAG retriever."""
        alpha = 1.0 - beta - omega
        return cls(vector_store, G, alpha=alpha, beta=beta, omega=omega)
