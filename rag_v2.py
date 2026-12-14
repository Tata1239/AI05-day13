"""Mini-Project 1: RAG v1 (baseline) vs. RAG v2 (Hybrid BM25+Vector RRF + Cross-Encoder Rerank)."""

import argparse
from pathlib import Path
import re
import time
from typing import Callable

import chromadb

from chunking_compare import build_chunk_records, load_section_handbooks
from embed_cache import embed, generate_cached
from hybrid_rerank import HybridRerankRetriever, load_policy_chunks


DOCS_DIR = Path(__file__).resolve().parent / "docs"
CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"
DEFAULT_VECTOR_THRESHOLD = 0.55


def extract_citations(text: str) -> list[str]:
    """Extract chunk_id references from [chunk_id] or [id1, id2] bracketed citations."""
    found: list[str] = []
    for group in re.findall(r"\[([^\]]+)\]", text):
        for chunk_id in re.findall(r"[A-Za-z0-9_-]+#c\d+", group):
            if chunk_id not in found:
                found.append(chunk_id)
    return found


class RagV1Baseline:
    """Baseline v1: Fixed 500-char handbook chunks + Vector-only retrieval (k=3)."""

    def __init__(
        self,
        docs_dir: Path = DOCS_DIR,
        chroma_dir: Path = CHROMA_DIR,
        collection_name: str = "mini_rag_v1_baseline",
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        generate_fn: Callable[[str, str], dict] | None = None,
    ) -> None:
        self.embed_fn = embed_fn
        self._generate_fn = generate_fn or (lambda sys_p, usr_p: generate_cached(sys_p, usr_p))
        handbooks = load_section_handbooks(docs_dir)
        self.chunks = build_chunk_records(handbooks, "fixed_500")
        self.chunk_map = {c["chunk_id"]: c for c in self.chunks}

        vectors = embed([c["text"] for c in self.chunks], embed_fn=embed_fn)
        client = chromadb.PersistentClient(path=str(chroma_dir))
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass
        self._col = client.create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})
        self._col.add(
            ids=[c["chunk_id"] for c in self.chunks],
            documents=[c["text"] for c in self.chunks],
            embeddings=vectors,
            metadatas=[{"source": c["source"], "section": c["section"]} for c in self.chunks],
        )

    def retrieve(self, query: str, k: int = 3) -> list[dict]:
        q_vec = embed([query], embed_fn=self.embed_fn)[0]
        res = self._col.query(query_embeddings=[q_vec], n_results=min(k, len(self.chunks)), include=["distances"])
        return [
            {**self.chunk_map[cid], "score": round(1.0 - float(dist), 4)}
            for cid, dist in zip(res["ids"][0], res["distances"][0])
        ]

    def answer(self, query: str, k: int = 3, threshold: float = DEFAULT_VECTOR_THRESHOLD) -> dict:
        start = time.perf_counter()
        hits = self.retrieve(query, k=k)
        top_score = hits[0]["score"] if hits else 0.0
        if not hits or top_score < threshold:
            return {
                "query": query,
                "refused": True,
                "top_score": top_score,
                "citations": [],
                "retrieved": hits,
                "input_tokens": 0,
                "output_tokens": 0,
                "latency_ms": round((time.perf_counter() - start) * 1000.0, 2),
                "answer": f"I don't know (score {top_score:.4f} < {threshold:.2f}).",
            }

        context = "\n\n".join(f"[{h['chunk_id']}]\n{h['text']}" for h in hits)
        sys_p = (
            "Answer the question using ONLY the <context>. Cite chunk IDs inline like [chunk_id]. "
            "If the answer is not in <context>, reply: I don't know."
        )
        usr_p = f"<context>\n{context}\n</context>\n\nQuestion: {query}"
        gen = self._generate_fn(sys_p, usr_p)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        text = gen["text"]
        return {
            "query": query,
            "refused": "i don't know" in text.lower(),
            "top_score": top_score,
            "citations": extract_citations(text),
            "retrieved": hits,
            "input_tokens": gen["input_tokens"],
            "output_tokens": gen["output_tokens"],
            "latency_ms": latency_ms,
            "answer": text,
        }


class RagV2Improved:
    """RAG v2: Policy-boundary overlapping chunks + BM25/Vector RRF Hybrid + Cross-Encoder Reranking."""

    def __init__(
        self,
        docs_dir: Path = DOCS_DIR,
        chroma_dir: Path = CHROMA_DIR,
        collection_name: str = "mini_rag_v2_hybrid",
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        rerank_fn: Callable[[str, list[str]], list[float]] | None = None,
        generate_fn: Callable[[str, str], dict] | None = None,
    ) -> None:
        self._generate_fn = generate_fn or (lambda sys_p, usr_p: generate_cached(sys_p, usr_p))
        self.chunks = load_policy_chunks(docs_dir)
        self.retriever = HybridRerankRetriever(
            self.chunks,
            chroma_dir=chroma_dir,
            collection_name=collection_name,
            embed_fn=embed_fn,
            rerank_fn=rerank_fn,
        )

    def retrieve(self, query: str, k: int = 3) -> list[dict]:
        return self.retriever.hybrid_rerank(query, k=k, candidate_k=10)

    def answer(self, query: str, k: int = 3, vector_threshold: float = DEFAULT_VECTOR_THRESHOLD) -> dict:
        start = time.perf_counter()
        hits = self.retrieve(query, k=k)
        max_vec_score = max((h.get("vector_score", 0.0) for h in hits), default=0.0)
        top_rerank = hits[0]["rerank_score"] if hits else -10.0

        # Refuse if semantic similarity across candidates is below threshold and cross-encoder scores negative
        if not hits or (max_vec_score < vector_threshold and top_rerank < 0.0):
            return {
                "query": query,
                "refused": True,
                "top_score": max_vec_score,
                "top_rerank": top_rerank,
                "citations": [],
                "retrieved": hits,
                "input_tokens": 0,
                "output_tokens": 0,
                "latency_ms": round((time.perf_counter() - start) * 1000.0, 2),
                "answer": f"I don't know (max_vec={max_vec_score:.4f} < {vector_threshold:.2f}, rerank={top_rerank:.2f}).",
            }

        context = "\n\n".join(
            f"[{h['chunk_id']}] (source={h['source']}, section={h['section']})\n{h['text']}"
            for h in hits
        )
        sys_p = (
            "You are a concise corporate HR/IT policy assistant. "
            "Answer ONLY using the provided <context> chunks. "
            "Cite supporting chunk IDs inline in square brackets like [01_annual_leave#c0]. "
            "If the context does not contain the answer, reply exactly: I don't know."
        )
        usr_p = f"<context>\n{context}\n</context>\n\nQuestion: {query}"
        gen = self._generate_fn(sys_p, usr_p)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        text = gen["text"]
        return {
            "query": query,
            "refused": "i don't know" in text.lower(),
            "top_score": max_vec_score,
            "top_rerank": top_rerank,
            "citations": extract_citations(text),
            "retrieved": hits,
            "input_tokens": gen["input_tokens"],
            "output_tokens": gen["output_tokens"],
            "latency_ms": latency_ms,
            "answer": text,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG v2 Demo CLI")
    parser.add_argument("--query", type=str, default=None, help="Run a single query on v1 vs v2")
    parser.add_argument("--demo", action="store_true", help="Run a 3-question interactive walkthrough demo")
    args = parser.parse_args()

    v1 = RagV1Baseline()
    v2 = RagV2Improved()

    demo_queries = (
        [args.query]
        if args.query
        else [
            "What tag keeps cloud sandbox instances running past 20:00 UTC?",
            "How many unused annual leave days carry over into Q1?",
            "What is the office cafeteria's Friday lunch menu?",
        ]
    )

    for q in demo_queries:
        r1 = v1.answer(q)
        r2 = v2.answer(q)
        print(f"=== Question: {q} ===")
        print(f"  [v1 Baseline] refused={r1['refused']} citations={r1['citations']} ({r1['latency_ms']} ms)")
        print(f"    {r1['answer']}")
        print(f"  [v2 Hybrid+Rerank] refused={r2['refused']} citations={r2['citations']} ({r2['latency_ms']} ms)")
        print(f"    {r2['answer']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
