"""Build the dense (FAISS) and sparse (BM25) indexes over the chunk table."""

import argparse
import hashlib
import json
import pickle
import re
import shutil
import time
from datetime import datetime

import faiss
import numpy as np
import pandas as pd
import psutil
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.config import (
    BM25_PATH,
    CHUNKS_PATH,
    EMB_SHARDS_DIR,
    EMBED_BATCH_SIZE,
    EMBED_MODEL,
    EMBED_SHARD_SIZE,
    EMBEDDINGS_PATH,
    FAISS_INDEX_PATH,
)

_TOKEN = re.compile(r"\w+")
ALIGNMENT_SAMPLE = 5
MANIFEST = EMB_SHARDS_DIR / "manifest.json"


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without English stopwords."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


def load_model() -> SentenceTransformer:
    """Load the embedding model on CPU, one torch thread per physical core."""
    torch.set_num_threads(psutil.cpu_count(logical=False) or 1)
    return SentenceTransformer(EMBED_MODEL, device="cpu")


def embed(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    """Encode texts into L2-normalised float32 embeddings."""
    vectors = model.encode(texts, batch_size=EMBED_BATCH_SIZE, normalize_embeddings=True, convert_to_numpy=True)
    return vectors.astype(np.float32)


def shard_path(i: int):
    """Path of the i-th embedding shard."""
    return EMB_SHARDS_DIR / f"shard_{i:03d}.npy"


def check_manifest(chunk_ids: list[str]) -> None:
    """Create the shard manifest, or fail if existing shards belong to another chunk table."""
    manifest = {
        "model": EMBED_MODEL,
        "shard_size": EMBED_SHARD_SIZE,
        "n_chunks": len(chunk_ids),
        "chunk_ids_sha1": hashlib.sha1("\n".join(chunk_ids).encode()).hexdigest(),
    }
    if MANIFEST.exists():
        if json.loads(MANIFEST.read_text(encoding="utf-8")) != manifest:
            raise SystemExit("existing shards do not match the current chunk table; rerun with --force")
        return
    EMB_SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def embed_in_shards(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    """Encode shard by shard, skipping shards already on disk, then concatenate."""
    n_shards = (len(texts) + EMBED_SHARD_SIZE - 1) // EMBED_SHARD_SIZE
    start = time.perf_counter()
    done_now = 0
    rows_now = 0
    for i in range(n_shards):
        path = shard_path(i)
        rows = texts[i * EMBED_SHARD_SIZE:(i + 1) * EMBED_SHARD_SIZE]
        if path.exists() and np.load(path, mmap_mode="r").shape[0] == len(rows):
            continue
        vectors = embed(model, rows)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, vectors)
        tmp.replace(path)
        done_now += 1
        rows_now += len(rows)
        elapsed = time.perf_counter() - start
        rate = rows_now / elapsed
        eta = (len(texts) - (i + 1) * EMBED_SHARD_SIZE) / rate / 60
        print(f"{datetime.now():%H:%M:%S} shard {i + 1}/{n_shards} saved "
              f"({rate:.1f} chunks/s, ~{max(eta, 0):.0f} min left)", flush=True)
    return np.concatenate([np.load(shard_path(i)) for i in range(n_shards)])


def build_faiss(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Inner-product index, i.e. cosine similarity on normalised vectors."""
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def check_alignment(model: SentenceTransformer, texts: list[str], index: faiss.IndexFlatIP, bm25: BM25Okapi) -> None:
    """Assert that row i of every artifact corresponds to row i of the chunk table."""
    assert index.ntotal == len(texts) == bm25.corpus_size, "artifact sizes differ"
    rng = np.random.default_rng(0)
    rows = rng.choice(len(texts), size=min(ALIGNMENT_SAMPLE, len(texts)), replace=False)
    fresh = model.encode([texts[i] for i in rows], normalize_embeddings=True, convert_to_numpy=True)
    stored = np.vstack([index.reconstruct(int(i)) for i in rows])
    assert np.allclose(fresh, stored, atol=1e-4), "FAISS rows are not aligned with the chunk table"
    for i in rows:
        assert bm25.doc_len[i] == len(tokenize(texts[i])), "BM25 rows are not aligned with the chunk table"


def validate(model: SentenceTransformer, texts: list[str], total: int) -> None:
    """Dry run on a few chunks: timing and alignment checks, nothing saved."""
    start = time.perf_counter()
    embeddings = embed(model, texts)
    rate = len(texts) / (time.perf_counter() - start)
    print(f"{rate:.1f} chunks/s; full corpus of {total} chunks would take about {total / rate / 60:.0f} min")
    check_alignment(model, texts, build_faiss(embeddings), BM25Okapi([tokenize(t) for t in texts]))
    print("alignment OK; validation run, nothing saved")


def main(limit: int | None, force: bool) -> None:
    """Embed chunks, build both indexes, verify alignment and save them."""
    outputs = (EMBEDDINGS_PATH, FAISS_INDEX_PATH, BM25_PATH)
    if limit is None and all(p.exists() for p in outputs) and not force:
        print("indexes exist, skipping (use --force to rebuild)")
        return
    chunks = pd.read_parquet(CHUNKS_PATH, columns=["chunk_id", "text"])
    texts = chunks["text"].tolist()
    model = load_model()
    print(f"torch threads: {torch.get_num_threads()}, batch size: {EMBED_BATCH_SIZE}")
    if limit is not None:
        validate(model, texts[:limit], len(texts))
        return

    if force:
        shutil.rmtree(EMB_SHARDS_DIR, ignore_errors=True)
    check_manifest(chunks["chunk_id"].tolist())
    embeddings = embed_in_shards(model, texts)
    index = build_faiss(embeddings)
    bm25 = BM25Okapi([tokenize(t) for t in texts])
    check_alignment(model, texts, index, bm25)
    print(f"alignment OK: {index.ntotal} rows, dim {embeddings.shape[1]}")

    np.save(EMBEDDINGS_PATH, embeddings)
    faiss.write_index(index, str(FAISS_INDEX_PATH))
    with BM25_PATH.open("wb") as f:
        pickle.dump(bm25, f)
    print("saved:", ", ".join(p.name for p in outputs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="validation run on the first N chunks, nothing saved")
    parser.add_argument("--force", action="store_true", help="discard shards and rebuild the indexes")
    args = parser.parse_args()
    main(args.limit, args.force)
