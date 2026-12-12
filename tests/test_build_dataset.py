import pandas as pd
import pytest

from src import build_dataset as bd
from src.build_dataset import Corpus, Query, assign_splits, build_query_record, check_no_leakage


def chunk(chunk_id, doc_id, index, source_type, role=None, text=None):
    return {"chunk_id": chunk_id, "doc_id": doc_id, "chunk_index": index, "source_type": source_type,
            "role": role, "text": text or f"text of {chunk_id}"}


@pytest.fixture
def corpus():
    rows = [chunk("q0", "se::1", 0, "forum", "question")]
    rows += [chunk(f"a{i}", "se::1", 1 + i, "forum", "accepted_answer") for i in range(5)]
    rows += [chunk("o0", "se::1", 6, "forum", "other_answer")]
    rows += [chunk(f"w{i}", "wiki::1", i, "article") for i in range(3)]
    rows += [chunk(f"x{i}", f"se::{10 + i}", 0, "forum", "accepted_answer") for i in range(30)]
    rows += [chunk(f"y{i}", f"se::{50 + i}", 0, "forum", "question") for i in range(5)]
    return Corpus(pd.DataFrame(rows))


@pytest.fixture
def forum_query(corpus):
    return bd.forum_queries([{"doc_id": "se::1", "title": "How to scale features?"}], corpus, 1)[0]


@pytest.fixture
def synthetic_query():
    record = {"query_id": "synq::w1", "query": "What is scaling?", "doc_id": "wiki::1", "source_chunk_id": "w1"}
    return bd.synthetic_queries([{**record, "accepted": True}, {**record, "accepted": False}])[0]


def scorer(corpus, values, default=0.0):
    by_text = {corpus.chunks[c]["text"]: v for c, v in values.items()}
    return lambda query, texts: [by_text.get(t, default) for t in texts]


def ids(record, pair_type):
    return [p["chunk_id"] for p in record["pairs"] if p["pair_type"] == pair_type]


def decided(record, decision):
    return [c["chunk_id"] for c in record["candidates"] if c["decision"] == decision]


def test_forum_pairs_respect_exclusions(corpus, forum_query):
    ranking = ["q0", "a1", "a4", "o0", "x0", "x1", "x2", "x3"]
    record = build_query_record(forum_query, ranking, corpus, scorer(corpus, {"a0": 5.0}))
    assert ids(record, "positive") == ["a0", "a1", "a2"]
    assert ids(record, "hard_retrieved") == ["x0", "x1", "x2"]
    assert ids(record, "same_thread_question") == ["q0"]
    assert len(ids(record, "random")) == bd.N_RANDOM_NEG
    used = {p["chunk_id"] for p in record["pairs"]}
    assert not used & {"a3", "a4", "o0"}
    assert record["excluded"] == {"same_thread_question": 1, "positive": 2, "same_thread_other_answer": 1}


def test_synthetic_pairs_exclude_same_article(corpus, synthetic_query):
    record = build_query_record(synthetic_query, ["w0", "w1", "x0", "w2", "x1", "x2"], corpus, scorer(corpus, {"w1": 5.0}))
    assert ids(record, "positive") == ["w1"]
    assert ids(record, "hard_retrieved") == ["x0", "x1", "x2"]
    assert ids(record, "same_thread_question") == []
    assert record["excluded"] == {"same_article": 2, "positive": 1}


def test_false_negatives_are_replaced_by_next_candidates(corpus, forum_query):
    values = {"a0": 1.0, "a1": 4.0, "x0": 4.0, "x1": 3.9, "x2": 9.0, "x4": 8.0}
    ranking = [f"x{i}" for i in range(8)]
    record = build_query_record(forum_query, ranking, corpus, scorer(corpus, values))
    assert decided(record, "false_negative") == ["x0", "x2", "x4"]
    assert ids(record, "hard_retrieved") == decided(record, "kept") == ["x1", "x3", "x5"]
    assert [c["ce_score"] for c in record["candidates"]] == [4.0, 3.9, 9.0, 0.0, 8.0, 0.0]


def test_candidates_below_the_floor_are_kept(corpus, forum_query):
    values = {"a0": -2.0, "a1": -3.0, "a2": -3.0, "x0": bd.CE_FN_FLOOR - 0.1, "x1": bd.CE_FN_FLOOR}
    record = build_query_record(forum_query, [f"x{i}" for i in range(6)], corpus, scorer(corpus, values))
    assert decided(record, "false_negative") == ["x1"]
    assert ids(record, "hard_retrieved") == ["x0", "x2", "x3"]


def test_questions_are_capped_and_never_false_negatives(corpus, forum_query):
    values = {"a0": 1.0, "y0": 9.0, "y1": 9.0, "y2": -5.0}
    ranking = ["y0", "y1", "x0", "y2", "x1", "x2"]
    record = build_query_record(forum_query, ranking, corpus, scorer(corpus, values))
    assert bd.N_HARD_NEG_MAX_QUESTIONS == 1
    assert ids(record, "hard_retrieved") == ["y0", "x0", "x1"]
    assert decided(record, "question_cap") == ["y1", "y2"]
    assert decided(record, "false_negative") == []


def test_duplicate_texts_and_copies_of_a_positive_are_skipped(corpus, forum_query):
    answer = "standardize each feature by removing the mean and dividing by the standard deviation"
    corpus.chunks["a0"]["text"] = answer
    corpus.chunks["x0"]["text"] = f"As explained elsewhere, {answer} of the column."
    corpus.chunks["x2"]["text"] = corpus.chunks["x1"]["text"].upper().replace(" ", "\n")
    record = build_query_record(forum_query, [f"x{i}" for i in range(6)], corpus, scorer(corpus, {}))
    assert decided(record, "positive_copy") == ["x0"]
    assert decided(record, "duplicate_text") == ["x2"]
    assert ids(record, "hard_retrieved") == ["x1", "x3", "x4"]


def test_question_cap_holds_when_candidates_run_out(corpus, forum_query):
    record = build_query_record(forum_query, ["y0", "y1", "x0", "y2"], corpus, scorer(corpus, {}))
    assert ids(record, "hard_retrieved") == ["y0", "x0"]


def test_auc_and_question_share():
    rows = [("positive", "accepted_answer", 2.0), ("positive", "accepted_answer", 4.0),
            ("hard_retrieved", "question", 3.0), ("hard_retrieved", "other_answer", 1.0),
            ("same_thread_question", "question", 5.0), ("random", "article", -9.0)]
    pairs = [{"pair_type": t, "chunk_role": r, "ce_score": s, "label": int(t == "positive")} for t, r, s in rows]
    assert bd.cross_encoder_auc(pairs) == {
        "all": 0.625, "without_same_thread_question": 0.833,
        "hard_retrieved": 0.75, "same_thread_question": 0.0, "random": 1.0,
    }
    assert bd.question_share(pairs[2:]) == {"hard_retrieved": 50.0, "all": 50.0}


def test_positive_kept_when_not_retrieved(corpus, synthetic_query):
    record = build_query_record(synthetic_query, ["x0", "x1", "x2"], corpus, scorer(corpus, {"w1": 5.0}))
    positive = next(p for p in record["pairs"] if p["label"] == 1)
    assert positive["chunk_id"] == "w1" and positive["retrieval_rank"] is None
    assert [p["retrieval_rank"] for p in record["pairs"] if p["pair_type"] == "hard_retrieved"] == [1, 2, 3]


def test_labels_types_and_random_negatives(corpus, forum_query):
    ranking = [f"x{i}" for i in range(5)]
    record = build_query_record(forum_query, ranking, corpus, scorer(corpus, {"a0": 5.0}))
    again = build_query_record(forum_query, ranking, corpus, scorer(corpus, {"a0": 5.0}))
    assert record == again
    assert {p["pair_type"] for p in record["pairs"]} == set(bd.PAIR_TYPES)
    assert all(p["label"] == int(p["pair_type"] == "positive") for p in record["pairs"])
    for chunk_id in ids(record, "random"):
        assert corpus.chunks[chunk_id]["doc_id"] != "se::1" and chunk_id not in ranking


def make_queries():
    forum = [Query(f"f{i}", f"title {i}", "forum_title", f"se::{i}", ("c",), frozenset("c")) for i in range(100)]
    synthetic = [
        Query(f"s{i}", f"question {i}", "synthetic", f"wiki::{i // 3}", ("c",), frozenset("c")) for i in range(120)
    ]
    return forum + synthetic


def test_splits_have_no_leakage_and_are_stratified():
    queries = make_queries()
    splits = assign_splits(queries)
    check_no_leakage(queries, splits)
    for source, total in (("forum_title", 100), ("synthetic", 120)):
        shares = [sum(splits[q.query_id] == s for q in queries if q.source == source) / total for s in bd.SPLITS]
        assert shares == pytest.approx(bd.SPLIT_RATIOS, abs=0.02)
    assert splits == assign_splits(queries)


def test_leakage_check_detects_shared_documents_and_queries():
    queries = make_queries()
    splits = assign_splits(queries)
    shared_doc = next(q for q in queries if q.source == "synthetic" and splits[q.query_id] == "train")
    with pytest.raises(AssertionError, match="positive document"):
        check_no_leakage(queries, {**splits, shared_doc.query_id: "test"})
    other = next(q for q in queries if splits[q.query_id] == "test")
    twin = Query("twin", other.text.upper(), "forum_title", "se::999", ("c",), frozenset("c"))
    with pytest.raises(AssertionError, match="query text"):
        check_no_leakage([*queries, twin], {**splits, "twin": "train"})
