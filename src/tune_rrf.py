"""Tune the BM25 weight of the RRF fusion on forum threads disjoint from the evaluation sample."""

import argparse
import json
import random

from tqdm import tqdm

from src.config import (
    RETRIEVAL_CANDIDATES,
    RETRIEVAL_EVAL_QUERIES,
    RETRIEVAL_REPORT_PATH,
    RRF_TUNING_QUERIES,
    RRF_TUNING_SEED,
    RRF_WEIGHT_GRID,
    TOP_K,
)
from src.eval_retrieval import first_hit, load_threads, retrieval_metrics, sample_threads, update_report
from src.retriever import HybridRetriever, _clean, rrf_fuse


def tuning_threads(n: int) -> list[dict]:
    """Draw n threads with the tuning seed, excluding every thread of the evaluation sample."""
    excluded = {t["doc_id"] for t in sample_threads(RETRIEVAL_EVAL_QUERIES)}
    pool = [t for t in load_threads() if t["doc_id"] not in excluded]
    sample = random.Random(RRF_TUNING_SEED).sample(pool, n)
    assert not excluded & {t["doc_id"] for t in sample}, "tuning and evaluation samples overlap"
    return sample


def first_hits(retriever: HybridRetriever, threads: list[dict], weights: list[float]) -> dict[float, list]:
    """First accepted-answer rank of each thread for every BM25 weight, ranking each query once."""
    hits: dict[float, list] = {w: [] for w in weights}
    for thread in tqdm(threads, desc="queries"):
        bm25 = [row for row, _ in retriever.bm25_ranking(thread["title"], RETRIEVAL_CANDIDATES)]
        dense = [row for row, _ in retriever.dense_ranking(thread["title"], RETRIEVAL_CANDIDATES)]
        for w in weights:
            rows = [row for row, _ in rrf_fuse([bm25, dense], [w, 1.0])[:TOP_K]]
            results = [
                {"rank": rank, "doc_id": retriever.chunks.at[row, "doc_id"],
                 "is_accepted": bool(_clean(retriever.chunks.at[row, "is_accepted"]))}
                for rank, row in enumerate(rows, start=1)
            ]
            hits[w].append(first_hit(results, thread["doc_id"]))
    return hits


def main(n_queries: int) -> None:
    """Compare BM25 weights on the tuning sample and record the result in the report."""
    threads = tuning_threads(n_queries)
    hits = first_hits(HybridRetriever(), threads, RRF_WEIGHT_GRID)
    grid = {str(w): retrieval_metrics(h) for w, h in hits.items()}
    best = max(RRF_WEIGHT_GRID, key=lambda w: (grid[str(w)]["mrr@10"], -w))

    previous = json.loads(RETRIEVAL_REPORT_PATH.read_text(encoding="utf-8")) if RETRIEVAL_REPORT_PATH.exists() else {}
    tuning = previous.get("rrf_tuning", {})
    tuning.setdefault("unweighted_baseline", {"bm25_weight": 1.0, "metrics": previous.get("metrics")})
    tuning.update({
        "n_queries": n_queries,
        "seed": RRF_TUNING_SEED,
        "disjoint_from_evaluation_sample": True,
        "selection_metric": "mrr@10",
        "grid": grid,
        "best_bm25_weight": best,
    })
    update_report({"rrf_tuning": tuning})

    print(f"{'w_bm25':<8}" + "".join(f"{name:>11}" for name in grid[str(best)]))
    for w, values in grid.items():
        print(f"{w:<8}" + "".join(f"{v:>11.3f}" for v in values.values()))
    print(f"best BM25 weight by MRR@10: {best}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-queries", type=int, default=RRF_TUNING_QUERIES, help="number of tuning threads")
    main(parser.parse_args().n_queries)
