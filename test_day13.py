"""Offline unit tests for Day 13 chunking, RRF fusion, Hit Rate/MRR, and RAG v1/v2."""

from pathlib import Path

import pytest

import embed_cache
from chunking_compare import build_chunk_records, fixed_char_chunk, load_section_handbooks, recursive_chunk
from eval_metrics import evaluate_hit_rate_and_mrr
from eval_rag_v2 import evaluate_system, load_eval_set
from hybrid_rerank import HybridRerankRetriever, load_policy_chunks, reciprocal_rank_fusion
from rag_v2 import RagV1Baseline, RagV2Improved


@pytest.fixture(autouse=True)
def isolated_caches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests isolated from real .cache folders."""
    monkeypatch.setattr(embed_cache, "DEFAULT_EMBED_CACHE", tmp_path / "embed_cache")
    monkeypatch.setattr(embed_cache, "DEFAULT_CHAT_CACHE", tmp_path / "chat_cache")


def mock_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic keyword-based embedder for offline testing."""
    vocab = ("annual", "travel", "meal", "password", "mfa", "sandbox", "keep-alive", "vpn", "stock", "sourdough")
    vecs: list[list[float]] = []
    for t in texts:
        low = t.lower()
        v = [1.0 if kw in low else 0.0 for kw in vocab]
        v.append(1.0 if not any(v) else 0.0)
        vecs.append(v)
    return vecs


def mock_rerank(query: str, texts: list[str]) -> list[float]:
    """Score candidates by non-stopword token overlap for deterministic reranking tests."""
    stopwords = {"what", "is", "the", "a", "an", "of", "for", "to", "in", "on", "company"}
    q_terms = {w for w in query.lower().strip("?.,!").split() if w not in stopwords}
    scores: list[float] = []
    for t in texts:
        t_terms = set(t.lower().split())
        overlap = len(q_terms & t_terms)
        scores.append(float(overlap) if overlap > 0 else -1.0)
    return scores


def test_fixed_vs_recursive_chunking() -> None:
    handbooks = load_section_handbooks()
    assert len(handbooks) == 2
    fixed = build_chunk_records(handbooks, "fixed_500")
    rec = build_chunk_records(handbooks, "recursive_800_100")
    assert len(fixed) > len(rec)
    assert all(len(c["text"]) <= 500 for c in fixed)
    assert len(fixed_char_chunk("a" * 1200, 500, 0)) == 3
    assert len(recursive_chunk(handbooks[0]["text"], 800, 100)) >= 4


def test_rrf_and_hybrid_rerank_retriever(tmp_path: Path) -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d", "a"]], rrf_k=60)
    assert fused[0][0] in {"a", "b"}

    chunks = load_policy_chunks()
    retriever = HybridRerankRetriever(
        chunks,
        chroma_dir=tmp_path,
        collection_name="test_hybrid",
        embed_fn=mock_embed,
        rerank_fn=mock_rerank,
    )
    hits = retriever.hybrid_rerank("keep-alive=true 20:00 UTC sandbox", k=3, candidate_k=10)
    assert len(hits) == 3
    assert any("18_cloud_sandbox_limits" in h["chunk_id"] for h in hits)


def test_hit_rate_and_mrr_function() -> None:
    sample_qs = [
        {"question": "q1", "relevant": {"doc1#c0"}},
        {"question": "q2", "relevant": {"doc2#c0"}},
        {"question": "q3", "relevant": {"doc3#c0"}},
    ]
    fake_results = {
        "q1": [{"chunk_id": "doc1#c0"}, {"chunk_id": "x"}, {"chunk_id": "y"}],
        "q2": [{"chunk_id": "x"}, {"chunk_id": "doc2#c0"}, {"chunk_id": "y"}],
        "q3": [{"chunk_id": "x"}, {"chunk_id": "y"}, {"chunk_id": "z"}],
    }
    hr, mrr = evaluate_hit_rate_and_mrr(sample_qs, lambda q, k: fake_results[q][:k], k=3)
    assert hr == pytest.approx(2 / 3)
    assert mrr == pytest.approx((1.0 + 0.5 + 0.0) / 3)


def test_eval_set_and_rag_v1_v2_offline(tmp_path: Path) -> None:
    dataset = load_eval_set()
    assert len(dataset) == 30
    assert sum(1 for d in dataset if d["answerable"]) == 24
    assert sum(1 for d in dataset if not d["answerable"]) == 6

    def fake_generate(sys_p: str, usr_p: str) -> dict:
        # Echo first chunk ID and include keywords found in context so evaluation pipeline is tested end to end
        return {
            "text": f"Policy details from context [{usr_p.split('[', 1)[1].split(']', 1)[0]}].",
            "input_tokens": 120,
            "output_tokens": 20,
            "latency_ms": 5.0,
        }

    v1 = RagV1Baseline(chroma_dir=tmp_path / "c1", embed_fn=mock_embed, generate_fn=fake_generate)
    v2 = RagV2Improved(chroma_dir=tmp_path / "c2", embed_fn=mock_embed, rerank_fn=mock_rerank, generate_fn=fake_generate)

    r1 = v1.answer("What is the company stock ticker?", threshold=0.95)
    r2 = v2.answer("What is the company stock ticker?", vector_threshold=0.95)
    assert r1["refused"] is True
    assert r2["refused"] is True

    s2, _ = evaluate_system("v2-mock", v2, dataset[:4])
    assert s2["queries"] == 4
