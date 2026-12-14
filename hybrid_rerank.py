"""Task 2: BM25 + Vector Hybrid Search with Reciprocal Rank Fusion (RRF) & Cross-Encoder Reranking."""

import os
from pathlib import Path
import re
from typing import Callable

import chromadb
from rank_bm25 import BM25Okapi

from embed_cache import embed, load_local_env


DOCS_DIR = Path(__file__).resolve().parent / "docs"
CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"
DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25."""
    return re.findall(r"[a-z0-9_.-]+", text.lower())


def load_policy_chunks(docs_dir: Path = DOCS_DIR) -> list[dict]:
    """Load the 20 HR/IT Markdown docs into overlapping chunks with metadata."""
    chunks: list[dict] = []
    for path in sorted(docs_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8").strip()
        section = "general"
        for line in raw.splitlines()[:5]:
            if line.lower().startswith("section:"):
                section = line.split(":", 1)[1].strip().lower()
                break
        cleaned = " ".join(raw.split())
        if len(cleaned) <= 240:
            parts = [cleaned]
        else:
            parts = []
            start = 0
            while start < len(cleaned):
                end = min(len(cleaned), start + 240)
                if end < len(cleaned):
                    sp = cleaned.rfind(" ", start + 50, end)
                    if sp > start:
                        end = sp
                parts.append(cleaned[start:end].strip())
                if end >= len(cleaned):
                    break
                start = max(end - 50, start + 1)

        for idx, part in enumerate(parts):
            chunks.append(
                {
                    "chunk_id": f"{path.stem}#c{idx}",
                    "source": path.name,
                    "section": section,
                    "text": part,
                }
            )
    return chunks


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    rrf_k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked ID lists using RRF: sum(1 / (rrf_k + rank))."""
    scores: dict[str, float] = {}
    for ranked_ids in ranked_lists:
        for rank, doc_id in enumerate(ranked_ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


class HybridRerankRetriever:
    """Supports vector-only, BM25-only, RRF hybrid, and Cross-Encoder reranking."""

    def __init__(
        self,
        chunks: list[dict],
        chroma_dir: Path = CHROMA_DIR,
        collection_name: str = "day13_hybrid_chunks",
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        rerank_fn: Callable[[str, list[str]], list[float]] | None = None,
    ) -> None:
        self.chunks = chunks
        self.chunk_map = {c["chunk_id"]: c for c in chunks}
        self.embed_fn = embed_fn
        self._rerank_fn = rerank_fn
        self._cross_encoder = None

        # BM25 index
        self._bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

        # Vector index in ChromaDB
        vectors = embed([c["text"] for c in chunks], embed_fn=embed_fn)
        client = chromadb.PersistentClient(path=str(chroma_dir))
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass
        self._col = client.create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})
        self._col.add(
            ids=[c["chunk_id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            embeddings=vectors,
            metadatas=[{"source": c["source"], "section": c["section"]} for c in chunks],
        )

    def _get_rerank_scores(self, query: str, texts: list[str]) -> list[float]:
        if self._rerank_fn is not None:
            return self._rerank_fn(query, texts)
        if self._cross_encoder is None:
            load_local_env()
            from sentence_transformers import CrossEncoder

            model_name = os.getenv("CROSS_ENCODER_MODEL", DEFAULT_CROSS_ENCODER)
            self._cross_encoder = CrossEncoder(model_name)
        scores = self._cross_encoder.predict([(query, t) for t in texts])
        return [float(s) for s in scores]

    def vector_search(self, query: str, k: int = 10) -> list[dict]:
        q_vec = embed([query], embed_fn=self.embed_fn)[0]
        res = self._col.query(query_embeddings=[q_vec], n_results=min(k, len(self.chunks)), include=["distances"])
        return [
            {**self.chunk_map[cid], "score": round(1.0 - float(dist), 4)}
            for cid, dist in zip(res["ids"][0], res["distances"][0])
        ]

    def bm25_search(self, query: str, k: int = 10) -> list[dict]:
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self.chunks, scores), key=lambda pair: float(pair[1]), reverse=True)[:k]
        return [{**c, "score": round(float(s), 4)} for c, s in ranked]

    def hybrid_rrf(self, query: str, k: int = 10, candidate_k: int = 10, rrf_k: int = 60) -> list[dict]:
        vec_hits = self.vector_search(query, k=candidate_k)
        bm25_hits = self.bm25_search(query, k=candidate_k)
        fused = reciprocal_rank_fusion(
            [[h["chunk_id"] for h in vec_hits], [h["chunk_id"] for h in bm25_hits]],
            rrf_k=rrf_k,
        )[:k]
        vec_scores = {h["chunk_id"]: h["score"] for h in vec_hits}
        return [
            {
                **self.chunk_map[cid],
                "score": round(score, 5),
                "vector_score": vec_scores.get(cid, 0.0),
            }
            for cid, score in fused
        ]

    def hybrid_rerank(self, query: str, k: int = 3, candidate_k: int = 10) -> list[dict]:
        fused_top = self.hybrid_rrf(query, k=candidate_k, candidate_k=candidate_k)
        ce_scores = self._get_rerank_scores(query, [h["text"] for h in fused_top])
        reranked = [
            {**h, "rerank_score": round(ce, 4), "rrf_score": h["score"], "score": round(ce, 4)}
            for h, ce in zip(fused_top, ce_scores)
        ]
        reranked.sort(key=lambda item: item["rerank_score"], reverse=True)
        return reranked[:k]


def main() -> int:
    chunks = load_policy_chunks()
    retriever = HybridRerankRetriever(chunks)

    queries = [
        "What tag keeps sandbox instances from shutting down at 20:00 UTC?",
        "WireGuard VPN idle disconnect timeout hours",
        "Can I connect my personal phone to Acme-Corp Wi-Fi?",
        "How soon must lost devices be reported to security@acme.internal?",
    ]

    for idx, q in enumerate(queries, start=1):
        vec_top = retriever.vector_search(q, k=3)
        bm25_top = retriever.bm25_search(q, k=3)
        rrf_top = retriever.hybrid_rrf(q, k=3, candidate_k=10)
        rerank_top = retriever.hybrid_rerank(q, k=3, candidate_k=10)

        print(f"=== Query {idx}: {q} ===")
        print(f"  Vector Top-3:        {[h['chunk_id'] for h in vec_top]}")
        print(f"  BM25 Top-3:          {[h['chunk_id'] for h in bm25_top]}")
        print(f"  Hybrid RRF Top-3:    {[h['chunk_id'] for h in rrf_top]}")
        print(f"  RRF + Rerank Top-3:  {[(h['chunk_id'], h['rerank_score']) for h in rerank_top]}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
