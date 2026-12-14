"""Task 4: Hit Rate@k and MRR evaluation function over 10 labelled questions (k=3 vs k=5)."""

from typing import Callable

from hybrid_rerank import HybridRerankRetriever, load_policy_chunks


LABELLED_10 = [
    {"question": "How many paid annual leave days carry over into Q1?", "relevant": {"01_annual_leave#c0", "01_annual_leave#c1"}},
    {"question": "When do I need a medical certificate for sick leave?", "relevant": {"02_sick_leave#c1"}},
    {"question": "How many weeks of paid leave do primary caregivers get?", "relevant": {"03_parental_leave#c0"}},
    {"question": "What is the daily meal limit during business travel?", "relevant": {"04_travel_expenses#c0"}},
    {"question": "How much is the one-time home office ergonomic stipend?", "relevant": {"05_home_office_stipend#c0"}},
    {"question": "Does the $1,200 annual learning budget roll over?", "relevant": {"06_learning_budget#c0", "06_learning_budget#c1"}},
    {"question": "Which three weekdays are hybrid employees on-site?", "relevant": {"07_remote_work_policy#c0"}},
    {"question": "When is the $2,000 referral bonus paid out?", "relevant": {"09_referral_bonus#c0"}},
    {"question": "What is the minimum corporate passphrase length?", "relevant": {"11_password_policy#c0"}},
    {"question": "What tag prevents cloud sandbox auto-shutdown at 20:00 UTC?", "relevant": {"18_cloud_sandbox_limits#c0", "18_cloud_sandbox_limits#c1"}},
]


def evaluate_hit_rate_and_mrr(
    dataset: list[dict],
    retrieve_fn: Callable[[str, int], list[dict]],
    k: int = 5,
) -> tuple[float, float]:
    """Return (hit_rate@k, MRR@k) over a labelled question set."""
    hits, rr_sum = 0, 0.0
    for item in dataset:
        top_ids = [h["chunk_id"] for h in retrieve_fn(item["question"], k)][:k]
        first_rank = next((idx + 1 for idx, cid in enumerate(top_ids) if cid in item["relevant"]), None)
        if first_rank is not None:
            hits += 1
            rr_sum += 1.0 / first_rank
    n = len(dataset)
    return (hits / n, rr_sum / n) if n else (0.0, 0.0)


def main() -> int:
    chunks = load_policy_chunks()
    retriever = HybridRerankRetriever(chunks)

    for label, fn in (
        ("Vector Baseline", retriever.vector_search),
        ("Hybrid RRF + Rerank", retriever.hybrid_rerank),
    ):
        hr3, mrr3 = evaluate_hit_rate_and_mrr(LABELLED_10, fn, k=3)
        hr5, mrr5 = evaluate_hit_rate_and_mrr(LABELLED_10, fn, k=5)
        print(f"=== {label} (10 labelled queries) ===")
        print(f"  k=3 -> Hit Rate@3: {hr3:.3f} | MRR@3: {mrr3:.3f}")
        print(f"  k=5 -> Hit Rate@5: {hr5:.3f} | MRR@5: {mrr5:.3f}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
