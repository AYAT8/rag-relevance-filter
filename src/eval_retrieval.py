"""Retrieval baselines: forum titles -> accepted answers, and synthetic questions -> their source chunk."""

import argparse
import json
import random
from collections import Counter

from tqdm import tqdm

from src.config import BM25_WEIGHT, INTERIM, RETRIEVAL_EVAL_QUERIES, RETRIEVAL_REPORT_PATH, SEED, SYNTH_PATH, TOP_K
from src.retriever import MODES, HybridRetriever

CUTOFFS = (1, 5, 10)
ROLES = ("question", "accepted_answer", "other_answer")
N_EXAMPLES = 2


def load_threads() -> list[dict]:
    """Forum threads sorted by doc_id, so that seeded sampling is reproducible."""
    with (INTERIM / "se_threads.jsonl").open(encoding="utf-8") as f:
        threads = [json.loads(line) for line in f]
    return sorted(threads, key=lambda t: t["doc_id"])


def sample_threads(n: int) -> list[dict]:
    """Draw n forum threads with the project seed."""
    return random.Random(SEED).sample(load_threads(), n)


def first_hit(results: list[dict], doc_id: str) -> int | None:
    """Rank of the first accepted-answer chunk of the same thread, if any."""
    return next((r["rank"] for r in results if r["doc_id"] == doc_id and r["is_accepted"]), None)


def source_rank(results: list[dict], chunk_id: str) -> int | None:
    """Rank of the source chunk of a synthetic question, if retrieved."""
    return next((r["rank"] for r in results if r["chunk_id"] == chunk_id), None)


def retrieval_metrics(hits: list[int | None]) -> dict:
    """Recall@k for each cutoff and MRR@10 from first-hit ranks."""
    n = len(hits)
    metrics = {f"recall@{k}": sum(h is not None and h <= k for h in hits) / n for k in CUTOFFS}
    metrics["mrr@10"] = sum(1 / h for h in hits if h is not None and h <= TOP_K) / n
    return {name: round(value, 4) for name, value in metrics.items()}


def pct(value: int, base: int) -> float:
    """Percentage rounded to one decimal."""
    return round(100 * value / base, 1)


def composition(all_results: list[tuple[str, list[dict]]]) -> dict:
    """Share of article/forum, same-thread roles and other-document chunks in the hybrid top-10."""
    counts: Counter = Counter()
    for doc_id, results in all_results:
        for r in results:
            counts[r["source_type"]] += 1
            if r["doc_id"] == doc_id:
                counts["same_thread"] += 1
                counts[f"same_thread_{r['role']}"] += 1
            else:
                counts["other_documents"] += 1
    total = sum(len(results) for _, results in all_results)
    same = counts["same_thread"] or 1
    return {
        "pct_article": pct(counts["article"], total),
        "pct_forum": pct(counts["forum"], total),
        "pct_same_thread": pct(counts["same_thread"], total),
        "same_thread_role_pct": {role: pct(counts[f"same_thread_{role}"], same) for role in ROLES},
        "pct_other_documents": pct(counts["other_documents"], total),
    }


def print_table(metrics: dict) -> None:
    """Print one row of metrics per retrieval mode."""
    names = list(next(iter(metrics.values())))
    print(f"{'mode':<8}" + "".join(f"{n:>11}" for n in names))
    for mode, values in metrics.items():
        print(f"{mode:<8}" + "".join(f"{values[n]:>11.3f}" for n in names))


def print_examples(threads: list[dict], all_results: list[tuple[str, list[dict]]]) -> None:
    """Show the hybrid top-5 for a few queries."""
    for thread, (_, results) in list(zip(threads, all_results))[:N_EXAMPLES]:
        print(f"\nquery: {thread['title']!r} ({thread['doc_id']})")
        for r in results[:5]:
            origin = "same thread" if r["doc_id"] == thread["doc_id"] else r["doc_id"]
            role = r["role"] or r["section"]
            snippet = r["text"][:120].replace("\n", " ")
            print(f"  {r['rank']}. [{r['source_type']} | {role} | {origin}] {snippet}")


def update_report(fields: dict) -> dict:
    """Merge fields into the report file, keeping sections written by other runs."""
    report = json.loads(RETRIEVAL_REPORT_PATH.read_text(encoding="utf-8")) if RETRIEVAL_REPORT_PATH.exists() else {}
    report.update(fields)
    RETRIEVAL_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RETRIEVAL_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def evaluate_synthetic() -> None:
    """Evaluate the three modes on accepted synthetic questions, target = their source chunk."""
    with SYNTH_PATH.open(encoding="utf-8") as f:
        queries = [q for q in map(json.loads, f) if q["accepted"]]
    retriever = HybridRetriever(BM25_WEIGHT)
    hits = {mode: [] for mode in MODES}
    for q in tqdm(queries, desc="queries"):
        for mode in MODES:
            hits[mode].append(source_rank(retriever.search(q["query"], k=TOP_K, mode=mode), q["source_chunk_id"]))
    metrics = {mode: retrieval_metrics(hits[mode]) for mode in MODES}
    update_report({"synthetic": {
        "n_queries": len(queries),
        "bm25_weight": retriever.bm25_weight,
        "query": "accepted synthetic question about a Wikipedia chunk",
        "target": "the source chunk of the question",
        "metrics": metrics,
    }})
    print_table(metrics)


def main(n_queries: int) -> None:
    """Evaluate the three retrieval modes on forum titles and save the report."""
    retriever = HybridRetriever(BM25_WEIGHT)
    threads = sample_threads(n_queries)
    hits = {mode: [] for mode in MODES}
    hybrid_results = []
    for thread in tqdm(threads, desc="queries"):
        for mode in MODES:
            results = retriever.search(thread["title"], k=TOP_K, mode=mode)
            hits[mode].append(first_hit(results, thread["doc_id"]))
            if mode == "hybrid":
                hybrid_results.append((thread["doc_id"], results))

    metrics = {mode: retrieval_metrics(hits[mode]) for mode in MODES}
    report = update_report({
        "n_queries": n_queries,
        "seed": SEED,
        "bm25_weight": retriever.bm25_weight,
        "query": "forum question title",
        "target": "any accepted-answer chunk of the same thread",
        "metrics": metrics,
        "hybrid_top10_composition": composition(hybrid_results),
    })
    print_table(metrics)
    print(json.dumps(report["hybrid_top10_composition"], indent=2))
    print_examples(threads, hybrid_results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-queries", type=int, default=RETRIEVAL_EVAL_QUERIES, help="number of sampled threads")
    parser.add_argument("--queries", choices=("forum", "synthetic"), default="forum", help="query set to evaluate")
    args = parser.parse_args()
    if args.queries == "synthetic":
        evaluate_synthetic()
    else:
        main(args.n_queries)
