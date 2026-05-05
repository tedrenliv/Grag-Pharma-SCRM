"""
Layer 1: Document ingestion pipeline.
Reads chunks from case book, risk factor taxonomy, and any additional
document files. Embeds them and builds the FAISS vector store.
"""
from __future__ import annotations
from pathlib import Path
from tqdm import tqdm
import numpy as np

from retrieval.vector_store import VectorStore, DocumentChunk
from retrieval.embedder import embed_batch
from data.loader import build_document_chunks_from_case_book, build_document_chunks_from_risk_factors


def build_vector_store(
    extra_chunk_dicts: list[dict] | None = None,
    show_progress: bool = True,
    save_path: str | Path | None = None,
) -> VectorStore:
    """
    Build and return a populated VectorStore from all available sources:
    1. Disruption case book (16 cases)
    2. Risk factor taxonomy (28 factors)
    3. Any additional document chunks passed in extra_chunk_dicts

    extra_chunk_dicts: list of dicts with keys matching DocumentChunk fields.
    """
    raw_chunks: list[dict] = []
    raw_chunks.extend(build_document_chunks_from_case_book())
    raw_chunks.extend(build_document_chunks_from_risk_factors())
    if extra_chunk_dicts:
        raw_chunks.extend(extra_chunk_dicts)

    doc_chunks = [
        DocumentChunk(
            chunk_id=d["chunk_id"],
            text=d["text"],
            source_node=d.get("source_node"),
            doc_type=d.get("doc_type", "document"),
            publication_date=d.get("publication_date"),
            sub_context=d.get("sub_context", "Both"),
            metadata={k: v for k, v in d.items()
                      if k not in ("chunk_id", "text", "source_node", "doc_type",
                                   "publication_date", "sub_context")},
        )
        for d in raw_chunks
    ]

    texts = [c.text for c in doc_chunks]
    if show_progress:
        print(f"Embedding {len(texts)} document chunks...")

    embeddings = embed_batch(texts, show_progress=show_progress)

    store = VectorStore()
    store.add_documents(doc_chunks, np.array(embeddings))

    if save_path:
        store.save(save_path)
        if show_progress:
            print(f"Vector store saved to {save_path}")

    return store


def ingest_text_file(
    file_path: str | Path,
    source_node: str | None,
    doc_type: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    publication_date: str | None = None,
    sub_context: str = "Both",
) -> list[dict]:
    """
    Read a plain text file, split into overlapping chunks, and return
    as list of chunk dicts ready for build_vector_store.
    """
    path = Path(file_path)
    text = path.read_text(encoding="utf-8", errors="replace")
    words = text.split()
    chunks = []
    start = 0
    chunk_idx = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_text = " ".join(words[start:end])
        chunks.append({
            "chunk_id": f"{path.stem}_chunk{chunk_idx}",
            "text": chunk_text,
            "source_node": source_node,
            "doc_type": doc_type,
            "publication_date": publication_date,
            "sub_context": sub_context,
        })
        start += chunk_size - chunk_overlap
        chunk_idx += 1
    return chunks
