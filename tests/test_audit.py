import json
from collections import Counter

import pytest

from src.audit_io import read_judgements
from src.judge_audit import judge_pairs, parse_judgement
from src.make_audit import draw_sample
from src.score_audit import audit_metrics, join_labels, render


def test_sample_is_stratified_and_shuffled():
    types = ["positive", "hard_retrieved", "same_thread_question", "random"]
    pairs = [{"pair_id": f"p_{t}_{i}", "pair_type": t} for t in types for i in range(60)]
    sample = draw_sample(pairs, 150)
    counts = Counter(p["pair_type"] for p in sample)
    assert counts == {"positive": 50, "hard_retrieved": 50, "same_thread_question": 25, "random": 25}
    assert len({p["pair_type"] for p in sample[:20]}) > 1
    assert sample == draw_sample(pairs, 150)


@pytest.mark.parametrize("raw", ["not json", '{"label": 2, "reason": "x"}', '{"reason": "x"}', "[1]", '{"label": 1'])
def test_unusable_judge_answers_are_rejected(raw):
    assert parse_judgement(raw) is None


def test_judge_resumes_after_interruption_and_retries_failures(tmp_path):
    path = tmp_path / "judge.jsonl"
    path.write_text('{"pair_id": "1", "label": 0, "reason": "done"}\n', encoding="utf-8")
    rows = [{"pair_id": str(i), "query": f"q{i}", "chunk_text": "text"} for i in (1, 2, 3)]
    asked = []

    def chat(query, passage):
        asked.append(query)
        return "broken" if query == "q3" and asked.count("q3") == 1 else json.dumps({"label": 1, "reason": "ok"})

    assert judge_pairs(rows, path, chat) == 1
    assert judge_pairs(rows, path, chat) == 0
    assert asked == ["q2", "q3", "q3"]
    assert {k: v["label"] for k, v in read_judgements(path).items()} == {"1": 0, "2": 1, "3": 1}


def test_metrics_by_pair_type():
    key = [{"pair_id": str(i), "pair_type": "positive" if i < 2 else "random", "label": str(int(i < 2)),
            "query_source": "forum_title"} for i in range(4)]
    judgements = {str(i): {"label": label} for i, label in enumerate([1, 0, 0, 0])}
    metrics = audit_metrics(join_labels(judgements, key))
    assert metrics["agreement"] == 0.75 and metrics["kappa"] == pytest.approx(0.5)
    assert metrics["disagreements"][("positive", "all")] == (1, 2)
    assert metrics["disagreements"][("random", "forum_title")] == (0, 2)
    assert "| `positive` | all | 2 | 1 | 50.0% |" in render(metrics)


def test_missing_judgements_are_refused():
    with pytest.raises(SystemExit):
        join_labels({}, [{"pair_id": "1", "pair_type": "random", "label": "0", "query_source": "synthetic"}])
