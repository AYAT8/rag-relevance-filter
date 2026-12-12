"""Label the audit pairs with a local LLM judge that sees neither the automatic label nor the pair type."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import ollama
from tqdm import tqdm

from src.audit_io import read_judgements, read_sheet
from src.config import AUDIT_JUDGE_PATH, AUDIT_PATH, JUDGE_MAX_TOKENS, JUDGE_MODEL, JUDGE_NUM_CTX, SEED

INSTRUCTION = (
    "You judge search results for a data science Q&A engine. Label a passage 1 if it contains information that "
    "answers the query, even partially. Label it 0 if it is only on the same topic, or if it only asks or restates "
    "the question. Judge only what the passage says. Reply with a JSON object: "
    '{"label": 0 or 1, "reason": "one short sentence"}.'
)
SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "integer", "enum": [0, 1]}, "reason": {"type": "string"}},
    "required": ["label", "reason"],
}

ChatFn = Callable[[str, str], str]


def ask_judge(query: str, passage: str) -> str:
    """Raw JSON answer of the judge for one pair."""
    response = ollama.chat(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": f"Query: {query}\n\nPassage:\n{passage}"},
        ],
        format=SCHEMA,
        options={"temperature": 0, "seed": SEED, "num_ctx": JUDGE_NUM_CTX, "num_predict": JUDGE_MAX_TOKENS},
    )
    return response["message"]["content"]


def parse_judgement(raw: str) -> dict | None:
    """Label and reason, or None if the answer is not the expected JSON."""
    try:
        answer = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(answer, dict) or answer.get("label") not in (0, 1):
        return None
    return {"label": int(answer["label"]), "reason": str(answer.get("reason", "")).strip()}


def judge_pairs(rows: list[dict], path: Path, chat: ChatFn) -> int:
    """Judge the rows missing from the output file; return the number of unusable answers."""
    done = read_judgements(path)
    failures = 0
    with path.open("a", encoding="utf-8") as f:
        for row in tqdm([r for r in rows if r["pair_id"] not in done], desc="judge"):
            judgement = parse_judgement(chat(row["query"], row["chunk_text"]))
            if judgement is None:
                failures += 1
                continue
            f.write(json.dumps({"pair_id": row["pair_id"], **judgement}, ensure_ascii=False) + "\n")
            f.flush()
    return failures


def main(force: bool) -> None:
    """Judge every audit pair, resuming after the ones already written."""
    if force:
        AUDIT_JUDGE_PATH.unlink(missing_ok=True)
    rows = read_sheet(AUDIT_PATH)
    if all(row["pair_id"] in read_judgements(AUDIT_JUDGE_PATH) for row in rows):
        print("all pairs judged, skipping (use --force to judge again)")
        return
    try:
        ollama.show(JUDGE_MODEL)
    except (ollama.ResponseError, ConnectionError) as exc:
        raise SystemExit(f"Ollama cannot serve {JUDGE_MODEL!r} ({exc}); check `ollama list`, then rerun") from exc
    failures = judge_pairs(rows, AUDIT_JUDGE_PATH, ask_judge)
    print(f"{len(read_judgements(AUDIT_JUDGE_PATH))} pairs judged, {failures} unusable answers (rerun to retry)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="discard existing judgements")
    main(parser.parse_args().force)
