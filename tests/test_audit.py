import csv
from collections import Counter

import pytest

from src.audit_io import read_annotations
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


@pytest.mark.parametrize("delimiter, encoding", [(",", "utf-8-sig"), (";", "cp1252")])
def test_annotations_survive_a_spreadsheet_save(tmp_path, delimiter, encoding):
    path = tmp_path / "audit.csv"
    with path.open("w", encoding=encoding, newline="") as f:
        writer = csv.writer(f, delimiter=delimiter)
        writer.writerow(["pair_id", "chunk_text", "human_label"])
        writer.writerow(["p_1", "caf\u00e9, two\nlines; end", "1"])
    assert read_annotations(path) == [{"pair_id": "p_1", "chunk_text": "caf\u00e9, two\nlines; end", "human_label": "1"}]


def test_audit_metrics_by_pair_type():
    key = [{"pair_id": str(i), "pair_type": "positive" if i < 2 else "random", "label": str(int(i < 2))} for i in range(4)]
    annotations = [{"pair_id": str(i), "human_label": label} for i, label in enumerate("1000")]
    metrics = audit_metrics(join_labels(annotations, key))
    assert metrics["agreement"] == 0.75 and metrics["kappa"] == pytest.approx(0.5)
    assert metrics["error_by_type"] == {"positive": (1, 2), "random": (0, 2)}
    assert "| positive | 2 | 1 | 50.0% |" in render(metrics)


def test_incomplete_annotations_are_refused():
    with pytest.raises(SystemExit):
        join_labels([{"pair_id": "1", "human_label": ""}], [{"pair_id": "1", "pair_type": "random", "label": "0"}])
