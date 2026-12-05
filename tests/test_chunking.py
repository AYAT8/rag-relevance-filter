import json

import pytest

from src.chunking import chunk_text, chunk_threads
from src.text_utils import word_count

MAX, OVERLAP, MIN = 50, 10, 8


def words(prefix: str, n: int) -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def paragraphs(n_paragraphs: int, size: int) -> str:
    return "\n".join(words(f"p{k}w", size) for k in range(n_paragraphs))


def test_word_limit_respected():
    chunks = chunk_text(paragraphs(12, 17), MAX, OVERLAP, MIN)
    assert len(chunks) > 1
    assert all(word_count(c) <= MAX for c in chunks[:-1])
    assert word_count(chunks[-1]) < MAX + MIN


def test_overlap_between_consecutive_chunks():
    chunks = chunk_text(paragraphs(12, 17), MAX, OVERLAP, MIN)
    for previous, current in zip(chunks, chunks[1:]):
        tail = previous.split()[-OVERLAP:]
        assert current.split()[:OVERLAP] == tail


def test_long_paragraph_uses_sliding_windows():
    text = words("w", 130)
    chunks = chunk_text(text, MAX, OVERLAP, MIN)
    assert [c.split()[0] for c in chunks] == ["w0", "w40", "w80"]
    assert all(word_count(c) <= MAX for c in chunks)
    assert chunks[-1].split()[-1] == "w129"


def test_code_block_never_cut():
    code = "[CODE]\n" + "\n".join(words(f"line{i}_", 6) for i in range(15)) + "\n[/CODE]"
    text = f"{words('intro', 20)}\n{code}\n{words('after', 40)}"
    chunks = chunk_text(text, MAX, OVERLAP, MIN)
    holding = [c for c in chunks if "[CODE]" in c]
    assert len(holding) == 1
    assert code in holding[0]
    assert all(c.count("[CODE]") == c.count("[/CODE]") for c in chunks)


def test_no_overlap_taken_from_code():
    code = "[CODE]\n" + words("x", 45) + "\n[/CODE]"
    chunks = chunk_text(f"{code}\n{words('next', 40)}", MAX, OVERLAP, MIN)
    assert chunks[1].startswith("next0")


def test_short_tail_merged_into_previous_chunk():
    text = f"{words('a', 45)}\n{words('b', 5)}"
    chunks = chunk_text(text, MAX, OVERLAP, MIN)
    assert len(chunks) == 1
    assert chunks[0].split()[-1] == "b4"
    assert word_count(chunks[0]) == 50


def test_short_tail_merge_does_not_duplicate_overlap():
    text = f"{words('a', 48)}\n{words('b', 6)}"
    chunks = chunk_text(text, MAX, OVERLAP, MIN)
    assert len(chunks) == 1
    assert word_count(chunks[0]) == 54


def test_short_lead_attached_to_following_code_block():
    code = "[CODE]\n" + words("x", 60) + "\n[/CODE]"
    chunks = chunk_text(f"Try this:\n{code}\n{words('after', 40)}", MAX, OVERLAP, MIN)
    assert chunks[0].startswith("Try this:\n[CODE]")
    assert chunks[0].endswith("[/CODE]")
    assert chunks[1].startswith("after0")


def test_short_single_chunk_kept():
    assert chunk_text("only five words here now", MAX, OVERLAP, MIN) == ["only five words here now"]


@pytest.fixture
def thread_file(tmp_path):
    long_answer = paragraphs(20, 25)
    thread = {
        "doc_id": "se::1", "title": "How to scale features?", "url": "https://x/q/1",
        "accepted_answer_id": 11,
        "posts": [
            {"post_id": 1, "role": "question", "score": 3, "text": words("q", 40), "n_words": 40},
            {"post_id": 11, "role": "accepted_answer", "score": 5, "text": "Use StandardScaler.", "n_words": 2},
            {"post_id": 12, "role": "other_answer", "score": -1, "text": "No idea.", "n_words": 2},
            {"post_id": 13, "role": "other_answer", "score": 1, "text": long_answer, "n_words": 500},
        ],
    }
    path = tmp_path / "threads.jsonl"
    path.write_text(json.dumps(thread) + "\n", encoding="utf-8")
    return path


def test_forum_ids_unique_and_accepted_answer_kept(thread_file):
    rows = chunk_threads(thread_file)
    ids = [r["chunk_id"] for r in rows]
    assert len(ids) == len(set(ids))
    assert any(r["is_accepted"] for r in rows)
    assert {r["post_id"] for r in rows} == {1, 11, 13}
    assert all("How to scale" not in r["text"] for r in rows)
