# AI05 Day 13 — Chunking, Hybrid Search, Reranking, Evaluation & RAG v2

Workspace for Week 3, Day 13 (`Module AI05`) extending the Day 12 HR/IT policy RAG assistant.

## Files
- `chunking_compare.py`: Fixed `500`-char vs. recursive `800/100` overlap chunking comparison across 5 queries.
- `hybrid_rerank.py`: BM25 (`rank_bm25`) + ChromaDB vector search fused with Reciprocal Rank Fusion (RRF) and reranked by `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- `precision_recall_hand.ipynb`: Executed notebook computing `precision@5` and `recall@5` by hand for 5 test questions.
- `eval_metrics.py`: `evaluate_hit_rate_and_mrr()` function comparing `k=3` vs. `k=5` over 10 labelled questions.
- `eval_set_30.jsonl`, `rag_v2.py`, `eval_rag_v2.py`: Mini-Project 1 comparing Baseline RAG v1 vs. Improved RAG v2 across 30 labelled queries (retrieval, answer, cost, and latency metrics).
- `test_day13.py`: Offline `pytest` suite.
