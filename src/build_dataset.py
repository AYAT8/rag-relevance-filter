"""Build the labelled (query, chunk) pairs used to train and evaluate the relevance filter."""

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

from src.config import (
    CE_BATCH_SIZE,
    CE_FN_FLOOR,
    CHUNKS_PATH,
    COPY_MIN_COVERAGE,
    COPY_NGRAM,
    CROSS_ENCODER_REF,
    MAX_POS_PER_QUERY,
    N_HARD_NEG,
    N_HARD_NEG_MAX_QUESTIONS,
    N_RANDOM_NEG,
    N_SAME_THREAD_Q_NEG,
    NEG_CANDIDATES,
    PAIRS_DIR,
    PAIRS_STATS_PATH,
    RETRIEVAL_MODE,
    SEED,
    SPLIT_RATIOS,
    SYNTH_PATH,
    TRAIN_N_FORUM_QUERIES,
)
from src.eval_retrieval import load_threads
from src.gen_queries import load_cross_encoder
from src.retriever import HybridRetriever

SPLITS = ("train", "val", "test")
PAIR_TYPES = ("positive", "hard_retrieved", "same_thread_question", "random")
WORK_PATH = PAIRS_DIR / "work.jsonl"
MANIFEST_PATH = PAIRS_DIR / "work_manifest.json"

ScoreFn = Callable[[str, list[str]], list[float]]


@dataclass(frozen=True)
class Query:
    """A query with its positive chunks; all_positives also holds those beyond MAX_POS_PER_QUERY."""

    query_id: str
    text: str
    source: str
    doc_id: str
    positives: tuple[str, ...]
    all_positives: frozenset[str]


class Corpus:
    """Chunk lookup by id and by document."""

    def __init__(self, chunks: pd.DataFrame) -> None:
        chunks = chunks.sort_values(["doc_id", "chunk_index"], kind="stable")
        columns = ["chunk_id", "doc_id", "source_type", "role", "text"]
        self.chunks = {row["chunk_id"]: row for row in chunks[columns].to_dict("records")}
        self.ids = list(self.chunks)
        self.by_doc: dict[str, list[str]] = {}
        for chunk_id, row in self.chunks.items():
            self.by_doc.setdefault(row["doc_id"], []).append(chunk_id)

    def with_role(self, doc_id: str, role: str) -> list[str]:
        """Chunks of a thread having the given role, in document order."""
        return [c for c in self.by_doc[doc_id] if self.chunks[c]["role"] == role]


def forum_queries(threads: list[dict], corpus: Corpus, n: int) -> list[Query]:
    """Seeded sample of thread titles; positives are the accepted-answer chunks."""
    queries = []
    for thread in random.Random(SEED).sample(threads, n):
        accepted = corpus.with_role(thread["doc_id"], "accepted_answer")
        queries.append(Query(
            query_id=f"forumq::{thread['doc_id']}",
            text=thread["title"],
            source="forum_title",
            doc_id=thread["doc_id"],
            positives=tuple(accepted[:MAX_POS_PER_QUERY]),
            all_positives=frozenset(accepted),
        ))
    return queries


def synthetic_queries(records: list[dict]) -> list[Query]:
    """Accepted synthetic questions; the positive is the source chunk."""
    return [
        Query(r["query_id"], r["query"], "synthetic", r["doc_id"],
              (r["source_chunk_id"],), frozenset([r["source_chunk_id"]]))
        for r in records if r["accepted"]
    ]


def exclusion_reason(query: Query, chunk_id: str, corpus: Corpus) -> str | None:
    """Why a retrieved chunk cannot be a hard negative, or None if it can."""
    if chunk_id in query.all_positives:
        return "positive"
    if corpus.chunks[chunk_id]["doc_id"] != query.doc_id:
        return None
    if query.source == "synthetic":
        return "same_article"
    return f"same_thread_{corpus.chunks[chunk_id]['role']}"


def random_negatives(query: Query, corpus: Corpus, avoid: set[str], n: int) -> list[str]:
    """Seeded random chunks from other documents, independent of the processing order."""
    rng = random.Random(f"{SEED}:{query.query_id}")
    picked: list[str] = []
    while len(picked) < n:
        chunk_id = rng.choice(corpus.ids)
        if corpus.chunks[chunk_id]["doc_id"] != query.doc_id and chunk_id not in avoid and chunk_id not in picked:
            picked.append(chunk_id)
    return picked


def copies_positive(text: str, positives: list[str]) -> bool:
    """True if the text contains most word n-grams of a positive, so it holds the same answer."""
    grams = ngrams(text)
    return any(p and len(p & grams) / len(p) >= COPY_MIN_COVERAGE for p in map(ngrams, positives))


def normalized(text: str) -> str:
    """Text without case and spacing differences."""
    return " ".join(text.lower().split())


def ngrams(text: str) -> set[tuple[str, ...]]:
    """Lowercase word n-grams of a text."""
    words = text.lower().split()
    return {tuple(words[i:i + COPY_NGRAM]) for i in range(len(words) - COPY_NGRAM + 1)}


def candidate_decision(
    is_question: bool, n_questions: int, ce_score: float, best_positive: float, is_duplicate: bool, is_copy: bool
) -> str:
    """Keep, skip or remove a candidate; a question holds no answer, so it is never a false negative."""
    if is_duplicate:
        return "duplicate_text"
    if is_question:
        return "kept" if n_questions < N_HARD_NEG_MAX_QUESTIONS else "question_cap"
    if is_copy:
        return "positive_copy"
    return "false_negative" if ce_score >= max(best_positive, CE_FN_FLOOR) else "kept"


def build_query_record(query: Query, ranking: list[str], corpus: Corpus, score: ScoreFn) -> dict:
    """Select and score every pair of one query, replacing likely false negatives."""
    reasons = {c: exclusion_reason(query, c, corpus) for c in ranking}
    candidates = [c for c in ranking if reasons[c] is None]
    same_thread = []
    if query.source == "forum_title":
        same_thread = corpus.with_role(query.doc_id, "question")[:N_SAME_THREAD_Q_NEG]
    randoms = random_negatives(query, corpus, set(ranking), N_RANDOM_NEG)

    scores: dict[str, float] = {}

    def add_scores(chunk_ids: list[str]) -> None:
        if chunk_ids:
            values = score(query.text, [corpus.chunks[c]["text"] for c in chunk_ids])
            scores.update(zip(chunk_ids, map(float, values)))

    add_scores([*query.positives, *same_thread, *randoms, *candidates[:N_HARD_NEG]])
    best_positive = max(scores[c] for c in query.positives)

    ranks = {c: r for r, c in enumerate(ranking, start=1)}
    positive_texts = [corpus.chunks[c]["text"] for c in query.positives]
    used_texts = {normalized(corpus.chunks[c]["text"]) for c in [*query.positives, *same_thread, *randoms]}
    hard: list[str] = []
    examined: list[dict] = []
    n_questions = 0
    for i, chunk_id in enumerate(candidates):
        if len(hard) == N_HARD_NEG:
            break
        if chunk_id not in scores:
            add_scores(candidates[i:i + N_HARD_NEG - len(hard)])
        text = corpus.chunks[chunk_id]["text"]
        is_question = corpus.chunks[chunk_id]["role"] == "question"
        decision = candidate_decision(
            is_question, n_questions, scores[chunk_id], best_positive,
            is_duplicate=normalized(text) in used_texts, is_copy=copies_positive(text, positive_texts),
        )
        if decision == "kept":
            hard.append(chunk_id)
            used_texts.add(normalized(text))
            n_questions += is_question
        examined.append({"chunk_id": chunk_id, "retrieval_rank": ranks[chunk_id],
                         "ce_score": round(scores[chunk_id], 4), "decision": decision})

    typed = [
        *((c, 1, "positive") for c in query.positives),
        *((c, 0, "hard_retrieved") for c in hard),
        *((c, 0, "same_thread_question") for c in same_thread),
        *((c, 0, "random") for c in randoms),
    ]
    return {
        "query_id": query.query_id,
        "pairs": [make_pair(query, c, label, kind, ranks.get(c), scores[c], corpus) for c, label, kind in typed],
        "excluded": dict(Counter(r for r in reasons.values() if r)),
        "candidates": examined,
    }


def make_pair(
    query: Query, chunk_id: str, label: int, pair_type: str, rank: int | None, ce_score: float, corpus: Corpus
) -> dict:
    """Output row for one pair; the hashed id does not reveal the label."""
    chunk = corpus.chunks[chunk_id]
    digest = hashlib.sha1(f"{query.query_id}|{chunk_id}".encode()).hexdigest()[:12]
    return {
        "pair_id": f"p_{digest}",
        "query_id": query.query_id,
        "query": query.text,
        "query_source": query.source,
        "split": None,
        "chunk_id": chunk_id,
        "chunk_source_type": chunk["source_type"],
        "chunk_role": chunk["role"],
        "text": chunk["text"],
        "label": label,
        "pair_type": pair_type,
        "retrieval_rank": rank,
        "ce_score": round(ce_score, 4),
    }


def assign_splits(queries: list[Query]) -> dict[str, str]:
    """Split queries by positive document, separately for each query source."""
    train_ratio, val_ratio, test_ratio = SPLIT_RATIOS
    splits: dict[str, str] = {}
    for source in sorted({q.source for q in queries}):
        subset = [q for q in queries if q.source == source]
        groups = [q.doc_id for q in subset]
        first = GroupShuffleSplit(n_splits=1, train_size=train_ratio, random_state=SEED)
        train, rest = next(first.split(subset, groups=groups))
        held_out = [subset[i] for i in rest]
        second = GroupShuffleSplit(n_splits=1, train_size=val_ratio / (val_ratio + test_ratio), random_state=SEED)
        val, test = next(second.split(held_out, groups=[q.doc_id for q in held_out]))
        splits.update({subset[i].query_id: "train" for i in train})
        splits.update({held_out[i].query_id: "val" for i in val})
        splits.update({held_out[i].query_id: "test" for i in test})
    return splits


def check_no_leakage(queries: list[Query], splits: dict[str, str]) -> None:
    """Assert that query ids, query texts and positive documents each live in a single split."""
    assert len(splits) == len(queries), "some queries have no split or share an id"
    for name, key in (("query text", lambda q: q.text.strip().lower()), ("positive document", lambda q: q.doc_id)):
        seen: dict[str, str] = {}
        for query in queries:
            split = splits[query.query_id]
            assert seen.setdefault(key(query), split) == split, f"{name} in two splits: {key(query)!r}"


def split_stats(records: list[dict], positive_docs: dict[str, str], split: str, corpus: Corpus) -> dict:
    """Statistics of one split."""
    pairs = [p for r in records for p in r["pairs"]]
    positives = [p for p in pairs if p["label"] == 1]
    negatives = [p for p in pairs if p["label"] == 0]
    decisions = count_decisions(records)
    by_source = {}
    for source in sorted({p["query_source"] for p in pairs}):
        subset = [r for r in records if r["pairs"][0]["query_source"] == source]
        source_pos = [p for p in positives if p["query_source"] == source]
        source_decisions = count_decisions(subset)
        source_hard = [sum(p["pair_type"] == "hard_retrieved" for p in r["pairs"]) for r in subset]
        by_source[source] = {
            "queries": len(subset),
            "pairs": sum(len(r["pairs"]) for r in subset),
            "pct_positives_not_in_top20": pct(sum(p["retrieval_rank"] is None for p in source_pos), len(source_pos)),
            "hard_candidates_examined": source_decisions.total(),
            "false_negatives_removed": source_decisions["false_negative"],
            "pct_examined_removed": pct(source_decisions["false_negative"], source_decisions.total()),
            "skipped_by_question_cap": source_decisions["question_cap"],
            "duplicate_texts_skipped": source_decisions["duplicate_text"],
            "copies_of_a_positive_removed": source_decisions["positive_copy"],
            "queries_without_hard_negative": source_hard.count(0),
            "queries_with_fewer_hard_negatives": sum(n < N_HARD_NEG for n in source_hard),
            "pct_question_chunks_in_negatives": question_share([p for p in negatives if p["query_source"] == source]),
            "cross_encoder_auc": cross_encoder_auc([p for p in pairs if p["query_source"] == source]),
        }
    foreign = [positive_docs.get(corpus.chunks[p["chunk_id"]]["doc_id"], split) != split for p in negatives]
    return {
        "queries": len(records),
        "pairs": len(pairs),
        "positives": len(positives),
        "negatives": len(negatives),
        "negatives_per_positive": round(len(negatives) / len(positives), 2),
        "by_pair_type": {t: sum(p["pair_type"] == t for p in pairs) for t in PAIR_TYPES},
        "by_query_source": by_source,
        "pct_positives_not_in_top20": pct(sum(p["retrieval_rank"] is None for p in positives), len(positives)),
        "hard_candidates_examined": decisions.total(),
        "false_negatives_removed": decisions["false_negative"],
        "pct_examined_removed": pct(decisions["false_negative"], decisions.total()),
        "queries_with_fewer_hard_negatives": sum(
            sum(p["pair_type"] == "hard_retrieved" for p in r["pairs"]) < N_HARD_NEG for r in records
        ),
        "exclusions_by_reason": dict(sum((Counter(r["excluded"]) for r in records), Counter())),
        "pct_negatives_from_positive_docs_of_other_splits": pct(sum(foreign), len(negatives)),
    }


def count_decisions(records: list[dict]) -> Counter:
    """Number of examined candidates per decision."""
    return Counter(c["decision"] for r in records for c in r["candidates"])


def question_share(negatives: list[dict]) -> dict[str, float]:
    """Percentage of forum question chunks among the retrieved and among all negatives."""
    hard = [p for p in negatives if p["pair_type"] == "hard_retrieved"]
    return {
        name: pct(sum(p["chunk_role"] == "question" for p in subset), len(subset))
        for name, subset in (("hard_retrieved", hard), ("all", negatives))
    }


def cross_encoder_auc(pairs: list[dict]) -> dict[str, float]:
    """AUC of the cross-encoder score: overall, without same-thread questions, and against each negative type."""
    kinds = {p["pair_type"] for p in pairs}
    subsets = {"all": kinds, "without_same_thread_question": kinds - {"same_thread_question"}}
    subsets |= {kind: {"positive", kind} for kind in PAIR_TYPES[1:] if kind in kinds}
    aucs = {}
    for name, kept in subsets.items():
        subset = [p for p in pairs if p["pair_type"] in kept]
        aucs[name] = round(float(roc_auc_score([p["label"] for p in subset], [p["ce_score"] for p in subset])), 3)
    return aucs


def pct(value: int, base: int) -> float:
    """Percentage rounded to one decimal."""
    return round(100 * value / base, 1) if base else 0.0


def load_queries(corpus: Corpus) -> list[Query]:
    """Forum and synthetic queries."""
    with SYNTH_PATH.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    return forum_queries(load_threads(), corpus, TRAIN_N_FORUM_QUERIES) + synthetic_queries(records)


def make_scorer() -> ScoreFn:
    """Cross-encoder scoring of one query against several texts."""
    model = load_cross_encoder()

    def score(query: str, texts: list[str]) -> list[float]:
        pairs = [(query, text) for text in texts]
        return model.predict(pairs, batch_size=CE_BATCH_SIZE, show_progress_bar=False).tolist()

    return score


def fingerprint(queries: list[Query]) -> dict:
    """Parameters and inputs that make partial results reusable."""
    content = json.dumps([[q.query_id, q.text, *sorted(q.all_positives)] for q in queries])
    return {
        "queries_sha1": hashlib.sha1(content.encode()).hexdigest(),
        "retrieval_mode": RETRIEVAL_MODE,
        "cross_encoder": CROSS_ENCODER_REF,
        "params": [NEG_CANDIDATES, N_HARD_NEG, N_HARD_NEG_MAX_QUESTIONS, CE_FN_FLOOR, COPY_NGRAM, COPY_MIN_COVERAGE,
                   N_SAME_THREAD_Q_NEG, N_RANDOM_NEG, MAX_POS_PER_QUERY, SEED],
    }


def load_work(queries: list[Query]) -> dict[str, dict]:
    """Partial results of an interrupted run, refused if inputs or parameters changed."""
    current = fingerprint(queries)
    if MANIFEST_PATH.exists():
        if json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) != current:
            raise SystemExit("partial results come from other inputs or parameters; rerun with --force")
    else:
        MANIFEST_PATH.write_text(json.dumps(current, indent=2), encoding="utf-8")
    if not WORK_PATH.exists():
        return {}
    with WORK_PATH.open(encoding="utf-8") as f:
        return {r["query_id"]: r for r in map(json.loads, f)}


def ranked_ids(retriever: HybridRetriever, query: Query) -> list[str]:
    """Chunk ids returned by the default retriever."""
    return [r["chunk_id"] for r in retriever.search(query.text, k=NEG_CANDIDATES)]


def estimate(n: int) -> None:
    """Time n random queries without saving anything."""
    corpus = Corpus(pd.read_parquet(CHUNKS_PATH))
    queries = load_queries(corpus)
    retriever, score = HybridRetriever(), make_scorer()
    sample = random.Random(SEED).sample(queries, n + 1)
    build_query_record(sample[0], ranked_ids(retriever, sample[0]), corpus, score)  # load the models
    search_time = 0.0
    start = time.perf_counter()
    for query in tqdm(sample[1:], desc="estimate"):
        t = time.perf_counter()
        ranking = ranked_ids(retriever, query)
        search_time += time.perf_counter() - t
        build_query_record(query, ranking, corpus, score)
    elapsed = time.perf_counter() - start
    print(f"{n} queries in {elapsed:.0f}s ({search_time:.0f}s retrieval, {elapsed - search_time:.0f}s scoring); "
          f"{len(queries)} queries would take about {elapsed / n * len(queries) / 60:.0f} min")


def write_outputs(queries: list[Query], records: dict[str, dict], corpus: Corpus) -> None:
    """Assign splits, check leakage, write one file per split and the statistics."""
    splits = assign_splits(queries)
    check_no_leakage(queries, splits)
    positive_docs = {q.doc_id: splits[q.query_id] for q in queries}
    stats = {}
    for split in SPLITS:
        selected = [records[q.query_id] for q in queries if splits[q.query_id] == split]
        with (PAIRS_DIR / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for record in selected:
                for pair in record["pairs"]:
                    f.write(json.dumps({**pair, "split": split}, ensure_ascii=False) + "\n")
        stats[split] = split_stats(selected, positive_docs, split, corpus)
    PAIRS_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


def main(force: bool) -> None:
    """Build all pairs, resuming after already processed queries."""
    outputs = [PAIRS_DIR / f"{s}.jsonl" for s in SPLITS] + [PAIRS_STATS_PATH]
    if force:
        for path in (*outputs, WORK_PATH, MANIFEST_PATH):
            path.unlink(missing_ok=True)
    if all(p.exists() for p in outputs):
        print("pairs exist, skipping (use --force to rebuild)")
        return
    PAIRS_DIR.mkdir(parents=True, exist_ok=True)
    corpus = Corpus(pd.read_parquet(CHUNKS_PATH))
    queries = load_queries(corpus)
    records = load_work(queries)
    todo = [q for q in queries if q.query_id not in records]
    if todo:
        retriever, score = HybridRetriever(), make_scorer()
        with WORK_PATH.open("a", encoding="utf-8") as f:
            for query in tqdm(todo, desc="queries"):
                record = build_query_record(query, ranked_ids(retriever, query), corpus, score)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                records[query.query_id] = record
    write_outputs(queries, records, corpus)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="discard partial and final results")
    parser.add_argument("--estimate", type=int, metavar="N", help="time N queries and exit, nothing saved")
    args = parser.parse_args()
    if args.estimate:
        estimate(args.estimate)
    else:
        main(args.force)
