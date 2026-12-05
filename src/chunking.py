"""Split Wikipedia sections and forum posts into overlapping, paragraph-aware chunks."""

import argparse
import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_WORDS,
    CHUNKS_PATH,
    CHUNKS_STATS_PATH,
    FORUM_MIN_POST_WORDS,
    INTERIM,
    MIN_CHUNK_WORDS,
)
from src.text_utils import word_count

WIKI_PATH = INTERIM / "wiki.jsonl"
FORUM_PATH = INTERIM / "se_threads.jsonl"

_CODE_BLOCK = re.compile(r"\[CODE\].*?\[/CODE\]", re.DOTALL)


@dataclass
class Piece:
    """A unit placed in a chunk: a paragraph, part of a long paragraph, a code block or an overlap."""

    text: str
    n_words: int
    is_code: bool = False
    continues: bool = False  # follows the previous piece inside the same paragraph
    is_overlap: bool = False


def split_units(text: str) -> list[Piece]:
    """Split text into paragraphs and indivisible [CODE] blocks."""
    units = []
    pos = 0
    for match in _CODE_BLOCK.finditer(text):
        units += _paragraphs(text[pos:match.start()])
        units.append(Piece(match.group(), word_count(match.group()), is_code=True))
        pos = match.end()
    return units + _paragraphs(text[pos:])


def _paragraphs(text: str) -> list[Piece]:
    return [Piece(p.strip(), word_count(p)) for p in text.split("\n") if p.strip()]


def split_long(piece: Piece, max_words: int, overlap: int) -> list[Piece]:
    """Cut a long paragraph into a first piece of max_words, then pieces of max_words - overlap."""
    if piece.is_code or piece.n_words <= max_words:
        return [piece]
    words = piece.text.split()
    step = max_words - overlap
    bounds = [0, max_words] + list(range(max_words + step, len(words), step))
    bounds = sorted(set(b for b in bounds if b < len(words))) + [len(words)]
    return [
        Piece(" ".join(words[a:b]), b - a, continues=i > 0)
        for i, (a, b) in enumerate(zip(bounds, bounds[1:]))
    ]


def overlap_tail(chunk: list[Piece], n_words: int) -> Piece | None:
    """Return the last n_words words of a chunk, never reaching into a code block."""
    words: list[str] = []
    for piece in reversed(chunk):
        if piece.is_code or len(words) >= n_words:
            break
        words = piece.text.split() + words
    words = words[-n_words:] if n_words > 0 else []
    return Piece(" ".join(words), len(words), is_overlap=True) if words else None


def render(chunk: list[Piece]) -> str:
    """Join chunk pieces, gluing continued paragraph parts with a space."""
    text = ""
    for i, piece in enumerate(chunk):
        if i > 0:
            text += " " if piece.continues else "\n"
        text += piece.text
    return text


def new_words(chunk: list[Piece]) -> int:
    """Count words of a chunk that are not overlap from the previous chunk."""
    return sum(p.n_words for p in chunk if not p.is_overlap)


def chunk_text(
    text: str,
    max_words: int = CHUNK_WORDS,
    overlap: int = CHUNK_OVERLAP,
    min_words: int = MIN_CHUNK_WORDS,
) -> list[str]:
    """Pack whole paragraphs into chunks of at most max_words, with overlap and a merged short tail."""
    pieces = [p for unit in split_units(text) for p in split_long(unit, max_words, overlap)]
    chunks: list[list[Piece]] = []
    current: list[Piece] = []
    size = 0
    for piece in pieces:
        # A chunk with too few new words absorbs the next piece instead of being closed alone.
        if current and size + piece.n_words > max_words and new_words(current) >= min_words:
            chunks.append(current)
            tail = overlap_tail(current, min(overlap, max_words - piece.n_words))
            current = [tail] if tail else []
            size = tail.n_words if tail else 0
        current.append(piece)
        size += piece.n_words
    if current:
        chunks.append(current)

    if len(chunks) > 1 and new_words(chunks[-1]) < min_words:
        last = chunks.pop()
        chunks[-1] += [p for p in last if not p.is_overlap]
    return [render(c) for c in chunks]


def chunk_articles(path: Path) -> list[dict]:
    """Chunk Wikipedia articles section by section."""
    rows = []
    for doc in read_jsonl(path):
        index = 0
        for s, section in enumerate(doc["sections"]):
            for j, text in enumerate(chunk_text(section["text"])):
                rows.append({
                    "chunk_id": f"{doc['doc_id']}::s{s}::c{j}",
                    "doc_id": doc["doc_id"],
                    "source_type": "article",
                    "chunk_index": index,
                    "n_words": word_count(text),
                    "text": text,
                    "title": doc["title"],
                    "url": doc["url"],
                    "section": section["heading"],
                    "role": None,
                    "post_id": None,
                    "post_score": None,
                    "is_accepted": None,
                })
                index += 1
    return rows


def chunk_threads(path: Path) -> list[dict]:
    """Chunk forum threads post by post, keeping every accepted answer."""
    rows = []
    for thread in read_jsonl(path):
        index = 0
        for post in thread["posts"]:
            accepted = post["role"] == "accepted_answer"
            if post["n_words"] < FORUM_MIN_POST_WORDS and not accepted:
                continue
            for j, text in enumerate(chunk_text(post["text"])):
                rows.append({
                    "chunk_id": f"{thread['doc_id']}::p{post['post_id']}::c{j}",
                    "doc_id": thread["doc_id"],
                    "source_type": "forum",
                    "chunk_index": index,
                    "n_words": word_count(text),
                    "text": text,
                    "title": thread["title"],
                    "url": thread["url"],
                    "section": None,
                    "role": post["role"],
                    "post_id": post["post_id"],
                    "post_score": post["score"],
                    "is_accepted": accepted,
                })
                index += 1
    return rows


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSON lines file."""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_frame(rows: list[dict]) -> pd.DataFrame:
    """Build the chunk table with nullable integer and boolean columns."""
    df = pd.DataFrame(rows)
    df["post_id"] = df["post_id"].astype("Int64")
    df["post_score"] = df["post_score"].astype("Int64")
    df["is_accepted"] = df["is_accepted"].astype("boolean")
    return df


def compute_stats(df: pd.DataFrame, threads: list[dict]) -> dict:
    """Summarise chunk counts, lengths, code share and accepted-answer coverage."""
    covered = set(df.loc[df["is_accepted"].fillna(False), "post_id"].astype(int))
    accepted = {t["accepted_answer_id"] for t in threads}
    words = df["n_words"]
    return {
        "chunks_per_source": df["source_type"].value_counts().to_dict(),
        "chunks_per_role": df["role"].value_counts().to_dict(),
        "n_words": {"min": int(words.min()), "median": float(statistics.median(words)), "max": int(words.max())},
        "n_words_by_source": {
            s: {"min": int(g.min()), "median": float(g.median()), "max": int(g.max())}
            for s, g in df.groupby("source_type")["n_words"]
        },
        "pct_chunks_over_limit": round(100 * float((words > CHUNK_WORDS).mean()), 2),
        "pct_chunks_with_code": round(100 * float(df["text"].str.contains("[CODE]", regex=False).mean()), 2),
        "accepted_answers_without_chunk": len(accepted - covered),
    }


def main(force: bool) -> None:
    """Chunk both sources and write the parquet table and statistics."""
    if CHUNKS_PATH.exists() and not force:
        print(f"{CHUNKS_PATH.name} exists, skipping (use --force to rebuild)")
        return
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = to_frame(chunk_articles(WIKI_PATH) + chunk_threads(FORUM_PATH))
    assert df["chunk_id"].is_unique, "duplicate chunk ids"
    df.to_parquet(CHUNKS_PATH, index=False)
    stats = compute_stats(df, read_jsonl(FORUM_PATH))
    CHUNKS_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild the chunk table")
    main(parser.parse_args().force)
