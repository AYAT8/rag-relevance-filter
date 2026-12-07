import numpy as np

from src import index as index_module
from src.eval_retrieval import composition, first_hit, retrieval_metrics
from src.index import tokenize
from src.retriever import rrf_fuse


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("The Random-Forest is GOOD, isn't it?") == ["random", "forest", "good", "isn", "t"]


def test_rrf_rewards_agreement_between_rankings():
    fused = rrf_fuse([[1, 2, 3], [3, 1, 4]], rrf_k=60)
    rows = [row for row, _ in fused]
    assert rows[:2] == [1, 3]
    assert set(rows) == {1, 2, 3, 4}
    assert abs(dict(fused)[1] - (1 / 61 + 1 / 62)) < 1e-12


def test_rrf_single_ranking_keeps_order():
    assert [row for row, _ in rrf_fuse([[7, 5, 9]])] == [7, 5, 9]


def test_first_hit_needs_accepted_chunk_of_same_thread():
    results = [
        {"rank": 1, "doc_id": "se::1", "is_accepted": False},
        {"rank": 2, "doc_id": "se::2", "is_accepted": True},
        {"rank": 3, "doc_id": "se::1", "is_accepted": True},
    ]
    assert first_hit(results, "se::1") == 3
    assert first_hit(results, "se::9") is None


def test_retrieval_metrics():
    metrics = retrieval_metrics([1, 3, None, 10])
    assert metrics["recall@1"] == 0.25
    assert metrics["recall@5"] == 0.5
    assert metrics["recall@10"] == 0.75
    assert metrics["mrr@10"] == round((1 + 1 / 3 + 1 / 10) / 4, 4)


def test_composition_percentages():
    results = [
        {"doc_id": "se::1", "source_type": "forum", "role": "accepted_answer"},
        {"doc_id": "se::1", "source_type": "forum", "role": "question"},
        {"doc_id": "wiki::5", "source_type": "article", "role": None},
        {"doc_id": "se::2", "source_type": "forum", "role": "other_answer"},
    ]
    comp = composition([("se::1", results)])
    assert comp["pct_article"] == 25.0
    assert comp["pct_same_thread"] == 50.0
    assert comp["same_thread_role_pct"]["accepted_answer"] == 50.0
    assert comp["pct_other_documents"] == 50.0


class FakeModel:
    def __init__(self):
        self.calls = 0

    def encode(self, texts, **_):
        self.calls += 1
        return np.array([[float(len(t)), 1.0] for t in texts], dtype=np.float32)


def test_shards_resume_skips_existing(tmp_path, monkeypatch):
    monkeypatch.setattr(index_module, "EMB_SHARDS_DIR", tmp_path)
    monkeypatch.setattr(index_module, "EMBED_SHARD_SIZE", 2)
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    first = FakeModel()
    full = index_module.embed_in_shards(first, texts)
    assert first.calls == 3 and full.shape == (5, 2)

    (tmp_path / "shard_001.npy").unlink()
    second = FakeModel()
    again = index_module.embed_in_shards(second, texts)
    assert second.calls == 1
    assert np.array_equal(full, again)


def test_rrf_weights_scale_each_ranking():
    fused = dict(rrf_fuse([[1, 2], [2, 1]], weights=[0.5, 1.0], rrf_k=60))
    assert abs(fused[1] - (0.5 / 61 + 1 / 62)) < 1e-12
    assert fused[2] > fused[1]


def test_rrf_zero_weight_equals_second_ranking():
    assert [row for row, _ in rrf_fuse([[9, 8, 7], [1, 2, 3]], weights=[0.0, 1.0])][:3] == [1, 2, 3]


def test_source_rank():
    from src.eval_retrieval import source_rank
    results = [{"rank": 1, "chunk_id": "a"}, {"rank": 2, "chunk_id": "b"}]
    assert source_rank(results, "b") == 2
    assert source_rank(results, "z") is None
