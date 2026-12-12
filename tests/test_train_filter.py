import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import fbeta_score

from src.train_filter import batches_by_length, choose_tau, classification_metrics, evaluate, pair_type_metrics


def test_tau_maximises_f2_over_every_threshold():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 200)
    scores = np.round(labels * 0.3 + rng.random(200), 2)
    tau = choose_tau(labels, scores)
    best = max(fbeta_score(labels, scores >= t, beta=2) for t in np.unique(scores))
    assert fbeta_score(labels, scores >= tau, beta=2) == pytest.approx(best)


def test_f2_favours_recall_over_precision():
    labels = np.array([1, 0, 0, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1])
    assert choose_tau(labels, scores) == 0.6
    assert choose_tau(labels, scores, beta=0.5) == 0.9


def test_tau_separates_perfect_scores():
    assert choose_tau(np.array([0, 0, 1, 1]), np.array([-5.0, -1.0, 2.0, 3.0])) == 2.0


def test_classification_metrics_at_tau():
    metrics = classification_metrics(np.array([1, 1, 0, 0, 0]), np.array([0.9, 0.2, 0.5, 0.1, 0.1]), 0.5)
    assert metrics["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 1}
    assert metrics["precision"] == metrics["recall"] == metrics["f2"] == 0.5
    assert metrics["pct_kept"] == pytest.approx(0.4)


@pytest.fixture
def scored():
    rows = [
        ("positive", 1, "accepted_answer", "forum_title", 0.9), ("positive", 1, None, "synthetic", 0.3),
        ("hard_retrieved", 0, "question", "forum_title", 0.1), ("hard_retrieved", 0, None, "synthetic", 0.8),
        ("hard_retrieved", 0, None, "synthetic", 0.2), ("same_thread_question", 0, "question", "forum_title", 0.7),
        ("random", 0, None, "synthetic", 0.0),
    ]
    return pd.DataFrame(rows, columns=["pair_type", "label", "chunk_role", "query_source", "model"])


def test_pair_type_metrics(scored):
    metrics = pair_type_metrics(scored, "model", 0.5)
    assert metrics["positive"] == {"n": 2, "recall": 0.5}
    assert metrics["random"] == {"n": 1, "rejection_rate": 1.0}
    assert metrics["same_thread_question"] == {"n": 1, "rejection_rate": 0.0}
    assert metrics["hard_retrieved"]["rejection_rate"] == pytest.approx(2 / 3)
    assert metrics["hard_retrieved"]["by_chunk_role"] == {
        "article": {"n": 2, "rejection_rate": 0.5}, "question": {"n": 1, "rejection_rate": 1.0},
    }


def test_evaluation_by_query_source(scored):
    metrics = evaluate(scored, "model", 0.5)
    assert metrics["n"] == 7
    assert {k: v["n"] for k, v in metrics["by_query_source"].items()} == {"forum_title": 3, "synthetic": 4}
    assert metrics["by_query_source"]["forum_title"]["recall"] == 1.0


def test_length_batches_cover_every_item_once():
    batches = batches_by_length([3, 9, 1, 7, 5], 2)
    assert batches == [[1, 3], [4, 0], [2]]
