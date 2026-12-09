"""Generate and filter synthetic questions for Wikipedia chunks with a local LLM."""

import argparse
import json
import random
import re
import statistics
import time
from collections import Counter
from datetime import datetime, timezone

import ollama
import pandas as pd
import torch
from sentence_transformers import CrossEncoder
from tqdm import tqdm

from src.config import (
    CE_MIN_SCORE,
    CHUNKS_PATH,
    CROSS_ENCODER_REF,
    GEN_MODEL,
    SEED,
    SYNTH_COPY_NGRAM,
    SYNTH_MAX_PER_DOC,
    SYNTH_MAX_TOKENS,
    SYNTH_MAX_WORDS,
    SYNTH_MIN_CHUNK_WORDS,
    SYNTH_MIN_WORDS,
    SYNTH_N_CHUNKS,
    SYNTH_PATH,
    SYNTH_SAMPLE_PATH,
    SYNTH_STATS_PATH,
    SYNTH_TEMPERATURE,
)

INSTRUCTION = (
    "You write search queries for a data science Q&A engine. Read the passage and write ONE natural question "
    "that a data science student could type, and that the passage answers. Rules: use your own words, do not "
    "copy phrases longer than 4 words; do not mention 'the passage', 'the text', 'the article' or 'this section'; "
    "6 to 25 words; end with '?'. Output only the question."
)
EXAMPLE_PASSAGE = (
    "Dropout randomly sets a fraction of the units of a layer to zero at each training step. This prevents units "
    "from co-adapting too much and acts as a regularizer, which reduces overfitting in large neural networks."
)
EXAMPLE_QUESTION = "Why does randomly switching off neurons during training help a neural network generalize better?"

_PREFIX = re.compile(r"^\s*(?:\*\*)?(?:question|query|q)\s*\d*\s*[:.\-]\s*(?:\*\*)?\s*", re.IGNORECASE)
_NUMBERING = re.compile(r"^\s*(?:\d+[.)]|[-*])\s+")
_QUOTES = "\"'`“”‘’«»"
_CONTEXT_REF = re.compile(
    r"\b(?:the|this|that|given|above|following)\s+(?:passage|text|article|section|paragraph)\b"
    r"|\bpassage\b|\baccording to\b|\bmentioned\b|\bdescribed above\b|\bthe above\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"\w+")


def sample_chunks(chunks: pd.DataFrame, n: int) -> list[str]:
    """Seeded sample of long-enough article chunks, at most SYNTH_MAX_PER_DOC per article."""
    eligible = chunks[(chunks["source_type"] == "article") & (chunks["n_words"] >= SYNTH_MIN_CHUNK_WORDS)]
    rng = random.Random(SEED)
    pool = []
    for _, group in sorted(eligible.groupby("doc_id"), key=lambda item: item[0]):
        ids = sorted(group["chunk_id"])
        pool += rng.sample(ids, min(SYNTH_MAX_PER_DOC, len(ids)))
    rng.shuffle(pool)
    return pool[:n]


def load_sample(chunks: pd.DataFrame) -> list[str]:
    """Load the saved sample order, or draw and save it."""
    if SYNTH_SAMPLE_PATH.exists():
        return json.loads(SYNTH_SAMPLE_PATH.read_text(encoding="utf-8"))
    sample = sample_chunks(chunks, SYNTH_N_CHUNKS)
    SYNTH_SAMPLE_PATH.write_text(json.dumps(sample, indent=0), encoding="utf-8")
    return sample


def build_messages(passage: str) -> list[dict]:
    """Chat messages: instruction, one worked example, then the passage."""
    return [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": f"Passage:\n{EXAMPLE_PASSAGE}"},
        {"role": "assistant", "content": EXAMPLE_QUESTION},
        {"role": "user", "content": f"Passage:\n{passage}"},
    ]


def check_model_available() -> None:
    """Stop early with a clear message if the Ollama server cannot serve the generator model."""
    try:
        ollama.show(GEN_MODEL)
    except (ollama.ResponseError, ConnectionError) as exc:
        raise SystemExit(
            f"Ollama cannot serve {GEN_MODEL!r} ({exc}). Start Ollama, check `ollama list`, "
            f"then rerun: processed chunks are skipped."
        ) from exc


def generate(passage: str) -> str:
    """Ask the generator model for one question about the passage."""
    response = ollama.chat(
        model=GEN_MODEL,
        messages=build_messages(passage),
        options={"temperature": SYNTH_TEMPERATURE, "num_predict": SYNTH_MAX_TOKENS, "seed": SEED},
    )
    return response["message"]["content"]


def clean_output(raw: str) -> str:
    """Keep the first non-empty line, without quotes, numbering or 'Question:'-like prefixes."""
    line = next((l for l in raw.strip().splitlines() if l.strip()), "")
    line = _NUMBERING.sub("", _PREFIX.sub("", line.strip()))
    return line.strip().strip(_QUOTES).strip().strip("*").strip()


def words(text: str) -> list[str]:
    """Lowercase word tokens."""
    return _WORD.findall(text.lower())


def copies_ngram(question: str, passage: str, n: int = SYNTH_COPY_NGRAM) -> bool:
    """True if the question shares an n-gram of n or more words with the passage."""
    q, p = words(question), words(passage)
    grams = {tuple(p[i:i + n]) for i in range(len(p) - n + 1)}
    return any(tuple(q[i:i + n]) in grams for i in range(len(q) - n + 1))


def text_reject_reason(question: str, passage: str, seen: set[str]) -> str | None:
    """First failed text filter (length, context reference, copy, duplicate), or None."""
    n_words = len(question.split())
    if not question:
        return "empty"
    if not SYNTH_MIN_WORDS <= n_words <= SYNTH_MAX_WORDS or not question.endswith("?"):
        return "length_or_format"
    if _CONTEXT_REF.search(question):
        return "context_reference"
    if copies_ngram(question, passage):
        return "copied_ngram"
    if question.lower() in seen:
        return "duplicate"
    return None


def load_cross_encoder() -> CrossEncoder:
    """Reference cross-encoder returning raw logits (0 is the 0.5 probability boundary)."""
    return CrossEncoder(CROSS_ENCODER_REF, device="cpu", activation_fn=torch.nn.Identity())


def read_records() -> list[dict]:
    """Records already written to the output file."""
    if not SYNTH_PATH.exists():
        return []
    with SYNTH_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def process_chunk(chunk: pd.Series, cross_encoder: CrossEncoder, seen: set[str]) -> dict:
    """Generate, clean and filter one question; return the output record."""
    start = time.perf_counter()
    question = clean_output(generate(chunk["text"]))
    gen_seconds = time.perf_counter() - start
    ce_score = float(cross_encoder.predict([(question, chunk["text"])])[0]) if question else None
    reason = apply_filters(question, chunk["text"], ce_score, seen)
    return {
        "query_id": f"synq::{chunk['chunk_id']}",
        "query": question,
        "source_chunk_id": chunk["chunk_id"],
        "doc_id": chunk["doc_id"],
        "accepted": reason is None,
        "reject_reason": reason,
        "ce_score": None if ce_score is None else round(ce_score, 4),
        "model": GEN_MODEL,
        "temperature": SYNTH_TEMPERATURE,
        "gen_seconds": round(gen_seconds, 2),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def compute_stats(records: list[dict]) -> dict:
    """Counts by outcome and reason, mean accepted length and mean generation time."""
    accepted = [r for r in records if r["accepted"]]
    return {
        "processed": len(records),
        "accepted": len(accepted),
        "rejected": len(records) - len(accepted),
        "rejected_by_reason": dict(Counter(r["reject_reason"] for r in records if not r["accepted"]).most_common()),
        "acceptance_rate": round(len(accepted) / len(records), 3) if records else 0,
        "mean_words_accepted": round(statistics.mean(len(r["query"].split()) for r in accepted), 1) if accepted else 0,
        "mean_seconds_per_question": round(statistics.mean(r["gen_seconds"] for r in records), 2) if records else 0,
    }


def apply_filters(question: str, passage: str, ce_score: float | None, seen: set[str]) -> str | None:
    """Reject reason from the text filters, then the answerability threshold, or None."""
    reason = text_reject_reason(question, passage, seen)
    if reason is None and (ce_score is None or ce_score < CE_MIN_SCORE):
        reason = "not_answerable"
    return reason


def refilter_records(records: list[dict], texts: dict[str, str]) -> list[dict]:
    """Re-apply the current filters to stored questions in their original order, reusing ce_score."""
    seen: set[str] = set()
    updated = []
    for record in records:
        reason = apply_filters(record["query"], texts[record["source_chunk_id"]], record["ce_score"], seen)
        if reason is None:
            seen.add(record["query"].lower())
        updated.append({**record, "accepted": reason is None, "reject_reason": reason})
    return updated


def write_stats(records: list[dict]) -> None:
    """Save and print the statistics."""
    stats = {**compute_stats(records), "ce_min_score": CE_MIN_SCORE}
    SYNTH_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


def refilter() -> None:
    """Rewrite the output file with the current filters, without calling the generator."""
    texts = pd.read_parquet(CHUNKS_PATH, columns=["chunk_id", "text"]).set_index("chunk_id")["text"].to_dict()
    records = refilter_records(read_records(), texts)
    tmp = SYNTH_PATH.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(SYNTH_PATH)
    write_stats(records)


def main(limit: int | None, force: bool) -> None:
    """Generate questions for the sampled chunks, resuming after already processed ones."""
    check_model_available()
    if force:
        SYNTH_PATH.unlink(missing_ok=True)
        SYNTH_SAMPLE_PATH.unlink(missing_ok=True)
    chunks = pd.read_parquet(CHUNKS_PATH, columns=["chunk_id", "doc_id", "source_type", "n_words", "text"])
    sample = load_sample(chunks)
    records = read_records()
    done = {r["source_chunk_id"] for r in records}
    seen = {r["query"].lower() for r in records if r["accepted"]}
    todo = [c for c in sample if c not in done]
    if limit is not None:
        todo = todo[:limit]

    by_id = chunks.set_index("chunk_id", drop=False)
    cross_encoder = load_cross_encoder()
    with SYNTH_PATH.open("a", encoding="utf-8") as f:
        for chunk_id in tqdm(todo, desc="questions"):
            record = process_chunk(by_id.loc[chunk_id], cross_encoder, seen)
            if record["accepted"]:
                seen.add(record["query"].lower())
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            records.append(record)

    write_stats(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="process at most N new chunks")
    parser.add_argument("--force", action="store_true", help="discard previous results and the saved sample")
    parser.add_argument("--refilter", action="store_true", help="re-apply the filters to stored questions only")
    args = parser.parse_args()
    if args.refilter:
        refilter()
    else:
        main(args.limit, args.force)
