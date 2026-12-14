# Mini-Project 1 (AI05) — RAG v1 vs. RAG v2 Evaluation (30 Labelled Queries)

| System | Hit@3 | MRR@3 | Precision@3 | Recall@3 | Citation Rate | Answer Accuracy | Refusal Rate (Unans.) | Overall Pass | Tokens (30 Qs) | Cost / 1k ($) | Mean Latency (ms) | p95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RAG v1 (Fixed 500 + Vector) | 0.875 | 0.743 | 0.292 | 0.875 | 0.708 | 1.000 | 1.000 | 0.667 | 11746 | $0.0000 | 3391.0 | 7441.2 |
| RAG v2 (Hybrid RRF + Rerank) | 1.000 | 1.000 | 0.597 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 8358 | $0.0000 | 2884.5 | 12791.8 |
