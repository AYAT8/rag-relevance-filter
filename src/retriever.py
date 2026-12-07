"""Hybrid BM25 + dense retrieval with reciprocal rank fusion."""

import pickle

import faiss
import numpy as np
import pandas as pd

from src.config import (
    BGE_QUERY_INSTRUCTION,
    BM25_PATH,
    BM25_WEIGHT,
    CHUNKS_PATH,
    FAISS_INDEX_PATH,
    RETRIEVAL_CANDIDATES,
    RETRIEVAL_MODE,
    RRF_K,
    TOP_K,
)
from src.index import load_model, tokenize

MODES = ("bm25", "dense", "hybrid")
METADATA = [
    "doc_id", "source_type", "chunk_index", "n_words", "title", "url", "section",
    "role", "post_id", "post_score", "is_accepted", "text",
]


def rrf_fuse(
    rankings: list[list[int]], weights: list[float] | None = None, rrf_k: int = RRF_K
) -> list[tuple[int, float]]:
    """Fuse ranked row lists with weight / (rrf_k + rank); ties keep the best single rank first."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[int, float] = {}
    best: dict[int, int] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, row in enumerate(ranking, start=1):
            scores[row] = scores.get(row, 0.0) + weight / (rrf_k + rank)
            best[row] = min(best.get(row, rank), rank)
    return sorted(scores.items(), key=lambda item: (-item[1], best[item[0]], item[0]))


def _clean(value):
    """Turn pandas missing values and numpy scalars into plain Python values."""
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return None
    return value.item() if isinstance(value, np.generic) else value


class HybridRetriever:
    """Search chunks with BM25, dense embeddings or their RRF fusion; artifacts load on first use."""

    def __init__(self, bm25_weight: float = BM25_WEIGHT) -> None:
        self.bm25_weight = bm25_weight
        self._chunks: pd.DataFrame | None = None
        self._bm25 = None
        self._index = None
        self._model = None

    @property
    def chunks(self) -> pd.DataFrame:
        if self._chunks is None:
            self._chunks = pd.read_parquet(CHUNKS_PATH)
        return self._chunks

    @property
    def bm25(self):
        if self._bm25 is None:
            with BM25_PATH.open("rb") as f:
                self._bm25 = pickle.load(f)
        return self._bm25

    @property
    def index(self) -> faiss.Index:
        if self._index is None:
            self._index = faiss.read_index(str(FAISS_INDEX_PATH))
        return self._index

    @property
    def model(self):
        if self._model is None:
            self._model = load_model()
        return self._model

    def bm25_ranking(self, query: str, n: int) -> list[tuple[int, float]]:
        """Top-n (row, BM25 score) pairs."""
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        top = np.argsort(-scores, kind="stable")[:n]
        return [(int(i), float(scores[i])) for i in top]

    def dense_ranking(self, query: str, n: int) -> list[tuple[int, float]]:
        """Top-n (row, cosine similarity) pairs, the query carrying the BGE instruction."""
        vector = self.model.encode([BGE_QUERY_INSTRUCTION + query], normalize_embeddings=True, convert_to_numpy=True)
        scores, rows = self.index.search(vector.astype(np.float32), n)
        return [(int(r), float(s)) for r, s in zip(rows[0], scores[0]) if r != -1]

    def search(self, query: str, k: int = TOP_K, mode: str = RETRIEVAL_MODE) -> list[dict]:
        """Return the top-k chunks with rank, score, per-method ranks, metadata and text."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        n = max(k, RETRIEVAL_CANDIDATES) if mode == "hybrid" else k
        bm25 = self.bm25_ranking(query, n) if mode in ("bm25", "hybrid") else []
        dense = self.dense_ranking(query, n) if mode in ("dense", "hybrid") else []
        bm25_rank = {row: r for r, (row, _) in enumerate(bm25, start=1)}
        dense_rank = {row: r for r, (row, _) in enumerate(dense, start=1)}
        if mode == "hybrid":
            ranked = rrf_fuse([[row for row, _ in bm25], [row for row, _ in dense]], [self.bm25_weight, 1.0])
        else:
            ranked = bm25 or dense
        return [self._result(rank, row, score, bm25_rank, dense_rank) for rank, (row, score) in enumerate(ranked[:k], 1)]

    def _result(self, rank: int, row: int, score: float, bm25_rank: dict, dense_rank: dict) -> dict:
        chunk = self.chunks.iloc[row]
        result = {
            "rank": rank,
            "chunk_id": chunk["chunk_id"],
            "score": score,
            "bm25_rank": bm25_rank.get(row),
            "dense_rank": dense_rank.get(row),
        }
        result.update({col: _clean(chunk[col]) for col in METADATA})
        return result
