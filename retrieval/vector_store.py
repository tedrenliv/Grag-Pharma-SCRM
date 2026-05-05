"""
FAISS-backed vector store for document chunks.
Each chunk is stored with its embedding and metadata (source_node, doc_type, date).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np


@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    source_node: str | None       # σ(c) ∈ V ∪ {⊥}
    doc_type: str
    publication_date: str | None
    sub_context: str = "Both"
    metadata: dict = field(default_factory=dict)


class VectorStore:
    """
    FAISS IndexFlatIP vector store.
    add_documents builds the index; search returns top-k chunks with scores.
    """

    def __init__(self):
        self._chunks: list[DocumentChunk] = []
        self._embeddings: np.ndarray | None = None
        self._index = None

    def add_documents(self, chunks: list[DocumentChunk], embeddings: np.ndarray) -> None:
        """
        Add chunks and their embeddings to the store.
        Rebuilds FAISS index after adding.
        """
        import faiss
        assert len(chunks) == len(embeddings), "Chunks and embeddings count mismatch"
        self._chunks.extend(chunks)
        if self._embeddings is None:
            self._embeddings = embeddings.astype(np.float32)
        else:
            self._embeddings = np.vstack([self._embeddings, embeddings.astype(np.float32)])
        dim = self._embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dim)
        self._index.add(self._embeddings)

    def search_raw(self, query_embedding: np.ndarray, k: int = 10) -> list[tuple[DocumentChunk, float]]:
        """
        Return top-k (chunk, cosine_similarity) pairs for a query vector.
        Note: does NOT apply G-RAG re-scoring; that is done by GRAGRetriever.
        """
        if self._index is None or len(self._chunks) == 0:
            return []
        q = query_embedding.astype(np.float32).reshape(1, -1)
        k_actual = min(k, len(self._chunks))
        scores, indices = self._index.search(q, k_actual)
        return [(self._chunks[i], float(scores[0][j]))
                for j, i in enumerate(indices[0]) if i >= 0]

    def get_all_chunks(self) -> list[DocumentChunk]:
        return list(self._chunks)

    def filter_by_metadata(self, **kwargs) -> list[DocumentChunk]:
        """Return chunks matching all given metadata key=value pairs."""
        result = []
        for chunk in self._chunks:
            if all(getattr(chunk, k, chunk.metadata.get(k)) == v for k, v in kwargs.items()):
                result.append(chunk)
        return result

    def __len__(self) -> int:
        return len(self._chunks)

    def save(self, path: str | Path) -> None:
        import faiss, pickle
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(path / "index.faiss"))
        with open(path / "chunks.pkl", "wb") as f:
            pickle.dump(self._chunks, f)
        np.save(path / "embeddings.npy", self._embeddings)

    @classmethod
    def load(cls, path: str | Path) -> "VectorStore":
        import faiss, pickle
        path = Path(path)
        store = cls()
        store._index = faiss.read_index(str(path / "index.faiss"))
        with open(path / "chunks.pkl", "rb") as f:
            store._chunks = pickle.load(f)
        store._embeddings = np.load(path / "embeddings.npy")
        return store
