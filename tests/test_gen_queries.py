import pandas as pd
import pytest

from src.gen_queries import (
    apply_filters,
    clean_output,
    compute_stats,
    copies_ngram,
    refilter_records,
    sample_chunks,
    text_reject_reason,
)

PASSAGE = (
    "Gradient boosting builds an ensemble of shallow decision trees sequentially, each new tree fitting "
    "the residual errors of the current ensemble."
)


@pytest.mark.parametrize("raw, expected", [
    ('"How does gradient boosting combine weak trees?"', "How does gradient boosting combine weak trees?"),
    ("Question: Why use shallow trees in boosting?", "Why use shallow trees in boosting?"),
    ("**Query:** What do residuals mean in boosting?", "What do residuals mean in boosting?"),
    ("1. What is boosting?\nExtra explanation line.", "What is boosting?"),
    ("\n\n  Q: Is boosting sequential?  \n", "Is boosting sequential?"),
    ("“Why fit residual errors one tree at a time?”", "Why fit residual errors one tree at a time?"),
])
def test_clean_output(raw, expected):
    assert clean_output(raw) == expected


def test_length_and_format_filter():
    assert text_reject_reason("Why boosting?", PASSAGE, set()) == "length_or_format"
    assert text_reject_reason("Why do boosting methods add trees one after another", PASSAGE, set()) == "length_or_format"
    long_question = " ".join(["word"] * 31) + "?"
    assert text_reject_reason(long_question, PASSAGE, set()) == "length_or_format"
    assert text_reject_reason("", PASSAGE, set()) == "empty"


@pytest.mark.parametrize("question", [
    "What does the passage say about adding trees in boosting?",
    "According to the author, why are boosting trees kept shallow?",
    "How does this section describe the sequence of boosting trees?",
    "What are some of the boosting libraries mentioned for tabular data?",
    "Which loss is described above for fitting boosting trees?",
    "Why is the above method sensitive to noisy labels in boosting?",
])
def test_context_reference_filter(question):
    assert text_reject_reason(question, PASSAGE, set()) == "context_reference"


def test_domain_word_text_is_not_a_context_reference():
    assert text_reject_reason("How can boosting be applied to text classification problems?", PASSAGE, set()) is None


def test_copied_ngram_filter():
    assert copies_ngram("Why fit the residual errors of the current ensemble?", PASSAGE)
    assert not copies_ngram("Why does each new boosting tree target remaining mistakes?", PASSAGE)
    assert not copies_ngram("Does a new tree fit the residual errors of the model?", PASSAGE)  # 5 shared words
    question = "Does a new tree fit the residual errors of the current ensemble?"
    assert text_reject_reason(question, PASSAGE, set()) == "copied_ngram"


def test_duplicate_filter_is_case_insensitive():
    question = "Why does each new boosting tree target remaining mistakes?"
    assert text_reject_reason(question, PASSAGE, {question.lower()}) == "duplicate"
    assert text_reject_reason(question, PASSAGE, set()) is None


def test_sample_caps_chunks_per_article_and_is_deterministic():
    rows = [
        {"chunk_id": f"wiki::{d}::s0::c{c}", "doc_id": f"wiki::{d}", "source_type": "article", "n_words": 80, "text": "x"}
        for d in range(4) for c in range(6)
    ]
    rows.append({"chunk_id": "se::1::p1::c0", "doc_id": "se::1", "source_type": "forum", "n_words": 80, "text": "x"})
    rows.append({"chunk_id": "wiki::9::s0::c0", "doc_id": "wiki::9", "source_type": "article", "n_words": 10, "text": "x"})
    chunks = pd.DataFrame(rows)
    sample = sample_chunks(chunks, 100)
    assert len(sample) == 12
    assert all(c.startswith("wiki::") and not c.startswith("wiki::9") for c in sample)
    assert sample == sample_chunks(chunks, 100)


def test_compute_stats():
    records = [
        {"query": "a b c d e f?", "accepted": True, "reject_reason": None, "gen_seconds": 2.0},
        {"query": "x", "accepted": False, "reject_reason": "length_or_format", "gen_seconds": 4.0},
    ]
    stats = compute_stats(records)
    assert stats["accepted"] == 1 and stats["rejected_by_reason"] == {"length_or_format": 1}
    assert stats["mean_words_accepted"] == 6 and stats["mean_seconds_per_question"] == 3.0


def test_both_is_not_a_context_reference():
    assert text_reject_reason("What is the difference between both bagging and boosting methods?", PASSAGE, set()) is None


def test_answerability_threshold():
    question = "Why does each new boosting tree target remaining mistakes?"
    assert apply_filters(question, PASSAGE, 0.5, set()) == "not_answerable"
    assert apply_filters(question, PASSAGE, 1.0, set()) is None
    assert apply_filters(question, PASSAGE, None, set()) == "not_answerable"


def test_refilter_records_updates_decisions_in_order():
    good = "Why does each new boosting tree target remaining mistakes?"
    records = [
        {"query": good, "source_chunk_id": "c1", "ce_score": 5.0, "accepted": True, "reject_reason": None},
        {"query": good, "source_chunk_id": "c1", "ce_score": 5.0, "accepted": True, "reject_reason": None},
        {"query": "Which boosting libraries are mentioned for tabular data?", "source_chunk_id": "c1",
         "ce_score": 5.0, "accepted": True, "reject_reason": None},
        {"query": "How are shallow boosting trees combined into one model?", "source_chunk_id": "c1",
         "ce_score": 0.4, "accepted": True, "reject_reason": None},
    ]
    updated = refilter_records(records, {"c1": PASSAGE})
    assert [r["reject_reason"] for r in updated] == [None, "duplicate", "context_reference", "not_answerable"]
    assert [r["accepted"] for r in updated] == [True, False, False, False]
