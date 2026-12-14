"""Mini-Project 1 Evaluation: Compare RAG v1 vs. RAG v2 across 30 labelled queries."""

import argparse
import json
from pathlib import Path

import numpy as np

from rag_v2 import RagV1Baseline, RagV2Improved


EVAL_PATH = Path(__file__).resolve().parent / "eval_set_30.jsonl"
LOGS_DIR = Path(__file__).resolve().parent / "logs"


def load_eval_set(path: Path = EVAL_PATH) -> list[dict]:
    """Load the 30 labelled evaluation queries."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def hit_matches_source(hit: dict, expected_source: str | None) -> bool:
    """Return True if hit came from expected_source (metadata or handbook source tag)."""
    if not expected_source:
        return False
    if hit.get("source") == expected_source:
        return True
    return f"[Source: {expected_source}]" in hit.get("text", "") or expected_source.replace(".md", "") in hit.get("text", "")


def evaluate_system(name: str, system, dataset: list[dict], k: int = 3, input_price_1m: float = 0.0, output_price_1m: float = 0.0) -> tuple[dict, list[dict]]:
    """Run all 30 queries and compute retrieval, answer, cost, and latency metrics."""
    answerable_items = [d for d in dataset if d["answerable"]]
    unanswerable_items = [d for d in dataset if not d["answerable"]]

    hits_count = 0
    rr_sum = 0.0
    precision_sum = 0.0
    recall_sum = 0.0
    citation_ok = 0
    keyword_ok = 0
    refusal_ok = 0

    latencies: list[float] = []
    total_in_tok = 0
    total_out_tok = 0
    records: list[dict] = []

    for idx, item in enumerate(dataset, start=1):
        res = system.answer(item["question"], k=k)
        latencies.append(res["latency_ms"])
        total_in_tok += res["input_tokens"]
        total_out_tok += res["output_tokens"]

        if item["answerable"]:
            expected = item["expected_source"]
            retrieved = res["retrieved"]
            match_ranks = [r_idx + 1 for r_idx, h in enumerate(retrieved) if hit_matches_source(h, expected)]
            tp = len(match_ranks)
            hit = tp > 0
            if hit:
                hits_count += 1
                rr_sum += 1.0 / match_ranks[0]
                recall_sum += 1.0
            precision_sum += tp / k

            has_citation = (not res["refused"]) and bool(res["citations"])
            citation_ok += int(has_citation)
            lower_ans = res["answer"].lower()
            has_kw = (not res["refused"]) and all(kw.lower() in lower_ans for kw in item["keywords"])
            keyword_ok += int(has_kw)
            status = "PASS" if (hit and has_citation and has_kw) else "FAIL"
        else:
            refused_cleanly = bool(res["refused"])
            refusal_ok += int(refused_cleanly)
            status = "PASS" if refused_cleanly else "FAIL"

        print(f"[{name} {idx:02d}/{len(dataset)}] {status} ({res['latency_ms']:.0f} ms) -> {item['question'][:55]}", flush=True)
        records.append(
            {
                "id": item["id"],
                "question": item["question"],
                "answerable": item["answerable"],
                "expected_source": item["expected_source"],
                "status": status,
                "refused": res["refused"],
                "citations": res["citations"],
                "top_score": res["top_score"],
                "input_tokens": res["input_tokens"],
                "output_tokens": res["output_tokens"],
                "latency_ms": res["latency_ms"],
                "answer": res["answer"],
            }
        )

    n_ans = len(answerable_items)
    n_unans = len(unanswerable_items)
    total_cost = (total_in_tok / 1_000_000) * input_price_1m + (total_out_tok / 1_000_000) * output_price_1m
    cost_per_1k = (total_cost / len(dataset)) * 1000.0 if dataset else 0.0

    summary = {
        "name": name,
        "queries": len(dataset),
        "hit_rate_at_3": hits_count / n_ans if n_ans else 0.0,
        "mrr_at_3": rr_sum / n_ans if n_ans else 0.0,
        "precision_at_3": precision_sum / n_ans if n_ans else 0.0,
        "recall_at_3": recall_sum / n_ans if n_ans else 0.0,
        "citation_rate": citation_ok / n_ans if n_ans else 0.0,
        "keyword_accuracy": keyword_ok / n_ans if n_ans else 0.0,
        "refusal_rate": refusal_ok / n_unans if n_unans else 0.0,
        "overall_pass": sum(1 for r in records if r["status"] == "PASS") / len(dataset),
        "total_tokens": total_in_tok + total_out_tok,
        "cost_per_1k": cost_per_1k,
        "mean_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "p95_latency_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
    }
    return summary, records


def format_eval_markdown(summaries: list[dict]) -> str:
    """Format before/after comparison table for Mini-Project 1."""
    lines = [
        "# Mini-Project 1 (AI05) — RAG v1 vs. RAG v2 Evaluation (30 Labelled Queries)",
        "",
        "| System | Hit@3 | MRR@3 | Precision@3 | Recall@3 | Citation Rate | Answer Accuracy | Refusal Rate (Unans.) | Overall Pass | Tokens (30 Qs) | Cost / 1k ($) | Mean Latency (ms) | p95 Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        lines.append(
            f"| {s['name']} | {s['hit_rate_at_3']:.3f} | {s['mrr_at_3']:.3f} | "
            f"{s['precision_at_3']:.3f} | {s['recall_at_3']:.3f} | {s['citation_rate']:.3f} | "
            f"{s['keyword_accuracy']:.3f} | {s['refusal_rate']:.3f} | {s['overall_pass']:.3f} | "
            f"{s['total_tokens']} | ${s['cost_per_1k']:.4f} | {s['mean_latency_ms']:.1f} | {s['p95_latency_ms']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate RAG v1 vs RAG v2 on 30 labelled queries.")
    parser.add_argument("--input-price", type=float, default=0.0, help="USD per 1M input tokens")
    parser.add_argument("--output-price", type=float, default=0.0, help="USD per 1M output tokens")
    args = parser.parse_args()

    dataset = load_eval_set()
    v1 = RagV1Baseline()
    v2 = RagV2Improved()

    s1, r1 = evaluate_system("RAG v1 (Fixed 500 + Vector)", v1, dataset, input_price_1m=args.input_price, output_price_1m=args.output_price)
    s2, r2 = evaluate_system("RAG v2 (Hybrid RRF + Rerank)", v2, dataset, input_price_1m=args.input_price, output_price_1m=args.output_price)

    md = format_eval_markdown([s1, s2])
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    (LOGS_DIR / "mini_project_eval.md").write_text(md, encoding="utf-8")
    (LOGS_DIR / "mini_project_eval.jsonl").write_text(
        "\n".join(json.dumps({"system": name, **rec}) for name, recs in (("v1", r1), ("v2", r2)) for rec in recs) + "\n",
        encoding="utf-8",
    )
    print("\n" + md)
    print(f"Saved logs to {LOGS_DIR / 'mini_project_eval.md'} and {LOGS_DIR / 'mini_project_eval.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
