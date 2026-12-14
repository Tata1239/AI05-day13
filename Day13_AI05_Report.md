Day 13 – AI05: Chunking, Hybrid Search, Reranking and RAG Evaluation

1. Day Overview and Setup

I started Day 13 by reviewing the objectives for the AI05 module. The session focused on improving retrieval quality through better chunking strategies, combining lexical and semantic search using Reciprocal Rank Fusion (RRF), reranking results with a cross-encoder, measuring ranked retrieval metrics, and delivering Mini-Project 1 as an upgraded RAG v2 system.

For the practical setup, I created a dedicated workspace in C:\Users\91949\Downloads\AI05_day13 with Python 3.12.16 managed by uv and copied over the 20 HR and IT Markdown policy documents and cached embeddings from Day 12. I installed the required libraries:

google-genai

chromadb

rank-bm25

sentence-transformers

numpy

pytest, nbformat, nbclient, and ipykernel

After completing the implementation, I ran the offline test suite (pytest test_day13.py -v), and all four unit tests passed in 4.72 seconds.

2. Comparing Chunking Strategies

For the first hands-on activity, I referred to Greg Kamradt's text splitting lesson and built chunking_compare.py to compare fixed character splitting against recursive boundary-aware splitting.

Because the individual Day 12 policy files were short (around 250–380 characters each), I combined the HR and IT documents into two multi-section handbook documents (hr_handbook.md and it_handbook.md) so chunking boundaries would visibly affect retrieval. I indexed both chunkers in ChromaDB using gemini-embedding-001 and compared the top-3 results across five queries.

Chunking summary:

Fixed 500-character chunking (0 overlap): produced 16 chunks with an average length of 461 characters.

Recursive 800-character chunking (100-character overlap): produced 13 chunks with an average length of 651 characters.

When I inspected the top-3 retrieved chunks across the five test queries, I observed that fixed 500-character splitting often cut right through the middle of sentences and policy sections (for example, Query 2 returned a chunk starting mid-word with "uously or split into two blocks..." from the previous policy before introducing travel expenses, and Query 5 failed to surface the cloud sandbox policy cleanly in the top results). Recursive splitting kept paragraph and policy headings more intact and preserved context across adjacent blocks with overlap.

Through this comparison, I understood that chunking directly controls what context reaches the retriever and why boundary-aware splitting with overlap prevents important rules from being split across disconnected chunks.

3. Hybrid Search with RRF and Cross-Encoder Reranking

In the next activity, I built hybrid_rerank.py to combine keyword search and vector search and then rerank the merged candidates.

I added BM25 lexical retrieval using rank_bm25 alongside the ChromaDB vector retriever. For each query, both retrievers returned their top-10 chunks, which I combined using Reciprocal Rank Fusion (RRF) with k = 60. I then passed the top-10 fused candidates to a local cross-encoder model (cross-encoder/ms-marco-MiniLM-L-6-v2 from sentence-transformers) to assign fine-grained query-passage relevance scores.

I tested this pipeline on four specific queries containing exact terms such as "20:00 UTC", "WireGuard", "Acme-Corp", and "security@acme.internal".

Selected results (RRF + Cross-Encoder Top-3):

Query 1 ("What tag keeps sandbox instances from shutting down at 20:00 UTC?"): 18_cloud_sandbox_limits#c0 (4.9623), 18_cloud_sandbox_limits#c1 (4.0559), 20_offboarding_it#c0 (-8.5861).

Query 2 ("WireGuard VPN idle disconnect timeout hours"): 13_vpn_access#c0 (5.2372), 13_vpn_access#c1 (-3.6451), 20_offboarding_it#c0 (-6.4444).

Query 3 ("Can I connect my personal phone to Acme-Corp Wi-Fi?"): 19_wifi_guest_network#c1 (3.6556), 19_wifi_guest_network#c0 (3.2425), 16_incident_response#c0 (-6.6753).

Query 4 ("How soon must lost devices be reported to security@acme.internal?"): 16_incident_response#c0 (7.4384), 12_mfa_policy#c1 (2.1977), 20_offboarding_it#c1 (-4.2576).

This experiment showed me two clear benefits: BM25 helps catch exact identifiers and policy terms that pure embeddings can rank lower (for example, BM25 ranked 19_wifi_guest_network#c0 first and surfaced 12_mfa_policy#c1 on lost devices), while the cross-encoder creates strong separation between truly relevant chunks (positive scores from +2.20 to +7.44) and unrelated chunks (negative scores from -3.65 to -8.59).

4. Precision@5 and Recall@5 by Hand

For this activity, I created and executed precision_recall_hand.ipynb to compute Precision@5 and Recall@5 by hand across five test questions with known relevant chunk IDs and top-5 retrieved results.

Using the formulas Precision@5 = TP / 5 and Recall@5 = TP / |relevant|, the notebook produced the following calculations:

Q1: TP = 2, Relevant = 2 -> Precision@5 = 2/5 = 0.40, Recall@5 = 2/2 = 1.00

Q2: TP = 2, Relevant = 2 -> Precision@5 = 2/5 = 0.40, Recall@5 = 2/2 = 1.00

Q3: TP = 1, Relevant = 2 -> Precision@5 = 1/5 = 0.20, Recall@5 = 1/2 = 0.50

Q4: TP = 1, Relevant = 1 -> Precision@5 = 1/5 = 0.20, Recall@5 = 1/1 = 1.00

Q5: TP = 0, Relevant = 2 -> Precision@5 = 0/5 = 0.00, Recall@5 = 0/2 = 0.00

Overall averages:

Mean Precision@5: 0.2400

Mean Recall@5: 0.7000

Working through these numbers manually helped me understand why Precision@k naturally drops when a query only has one or two relevant chunks inside a top-5 window, and why Recall@k and rank-aware metrics are needed alongside precision.

5. Hit Rate and MRR Evaluation in Python

Next, I implemented evaluate_hit_rate_and_mrr(dataset, retrieve_fn, k) in eval_metrics.py to measure Hit Rate@k and Mean Reciprocal Rank (MRR) across 10 labelled questions, comparing k = 3 and k = 5 for both the Vector Baseline and the Hybrid RRF + Rerank retriever.

Results over 10 labelled queries:

Vector Baseline: Hit Rate@3 = 1.000, MRR@3 = 1.000 | Hit Rate@5 = 1.000, MRR@5 = 1.000

Hybrid RRF + Rerank: Hit Rate@3 = 1.000, MRR@3 = 1.000 | Hit Rate@5 = 1.000, MRR@5 = 1.000

On these 10 straightforward single-policy questions, both retrievers placed the relevant chunk at rank 1 for every query, showing that a harder, broader evaluation set was needed to expose baseline weaknesses in Mini-Project 1.

6. Mini-Project 1: RAG v2 with Measured Improvements

For Mini-Project 1, I built eval_set_30.jsonl, rag_v2.py, and eval_rag_v2.py to evaluate a Baseline RAG v1 system against an upgraded RAG v2 system across 30 labelled queries (24 answerable questions spanning all 20 HR/IT policies and 6 unanswerable out-of-scope questions).

System Comparison:

Baseline (RAG v1): Fixed 500-character handbook chunks + vector-only retrieval (k = 3) + 0.55 similarity refusal threshold.

Improved (RAG v2): Policy-boundary overlapping chunks (40 chunks) + Improvement 1: Hybrid BM25 and vector retrieval fused with RRF + Improvement 2: Cross-encoder reranking (cross-encoder/ms-marco-MiniLM-L-6-v2) + grounded citation and refusal prompt.

Before and After Evaluation Results (30 Labelled Queries):

| Metric | RAG v1 (Fixed 500 + Vector) | RAG v2 (Hybrid RRF + Rerank) |
| :--- | :---: | :---: |
| Hit Rate@3 | 0.875 | 1.000 |
| MRR@3 | 0.743 | 1.000 |
| Precision@3 | 0.292 | 0.597 |
| Recall@3 | 0.875 | 1.000 |
| Citation Rate | 0.708 | 1.000 |
| Answer Accuracy | 1.000 | 1.000 |
| Refusal Rate (Unanswerable) | 1.000 | 1.000 |
| Overall Pass Rate | 0.667 (20/30) | 1.000 (30/30) |
| Total Tokens (30 Queries) | 11,746 | 8,358 |
| Cost per 1k Queries (Free Tier) | $0.0000 | $0.0000 |
| Mean Latency (ms) | 3,391.0 | 2,884.5 |
| p95 Latency (ms) | 7,441.2 | 12,791.8 |

Impact Analysis (Retrieval, Answers, Cost and Latency):

Retrieval and Answer Quality: RAG v2 improved Hit@3 from 0.875 to 1.000, MRR@3 from 0.743 to 1.000, and more than doubled Precision@3 from 0.292 to 0.597. It also raised Citation Rate from 0.708 to 1.000 and lifted Overall Pass Rate from 66.7% (20/30) to 100% (30/30), fixing baseline failures where fixed 500-character chunks missed exact policy sections or confused source labels. Both systems maintained 100% refusal accuracy on all 6 unanswerable questions.

Cost Impact: RAG v2 used 8,358 total tokens across the 30 queries compared to 11,746 tokens in RAG v1—a 28.8% reduction in token consumption—because tighter, well-bounded chunks avoided sending unrelated adjacent policy text into the LLM context. On the Google AI Studio free tier, both cost $0.0000 per 1,000 queries.

Latency Impact: Mean latency actually dropped from 3,391.0 ms (v1) to 2,884.5 ms (v2) thanks to smaller prompt contexts. However, p95 latency was higher in v2 (12,791.8 ms vs. 7,441.2 ms) because one query hit an HTTP 429 rate-limit backoff (15s retry) and the first query included local cross-encoder loading overhead.

Interactive Demo Verification (python rag_v2.py --demo):

On "What tag keeps cloud sandbox instances running past 20:00 UTC?", v1 failed to emit a valid chunk citation (citations=[]), whereas v2 answered accurately with exact chunk IDs ([18_cloud_sandbox_limits#c0, 18_cloud_sandbox_limits#c1]).

On "How many unused annual leave days carry over into Q1?", both answered "Up to 5 unused days", with v2 citing [01_annual_leave#c0] cleanly in 1,025.67 ms.

On the out-of-scope question "What is the office cafeteria's Friday lunch menu?", both systems refused cleanly with "I don't know."

Conclusion

I completed all Day 13 activities and delivered Mini-Project 1 with measured improvements over the Day 12 baseline. Comparing fixed 500-character splitting against boundary-aware chunking showed how easily naive chunking splits rules across boundaries and introduces noise.

Adding BM25 lexical search alongside vector embeddings via RRF and reranking candidates with a cross-encoder produced clear, measurable gains across all evaluation metrics, raising the overall pass rate on 30 labelled queries from 66.7% to 100% while cutting prompt token usage by 28.8%. Together with manual Precision@5/Recall@5 calculations, automated Hit Rate and MRR scripts, and passing unit tests, this module gave me a complete, repeatable workflow for evaluating and improving production RAG systems.
