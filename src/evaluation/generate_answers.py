"""Étape 1 : répond aux 20 questions avec et sans filtre, et enregistre les réponses.

python -m src.evaluation.generate_answers      (reprend là où il s'est arrêté)
"""

import json
import time
from pathlib import Path

from src.rag.baseline import ask_baseline
from src.rag.gemini_client import MODEL_NAME
from src.rag.relerag import ask_relerag

FOLDER = Path(__file__).resolve().parents[2] / "evaluation"
QUESTIONS = FOLDER / "questions.json"
ANSWERS = FOLDER / "answers.jsonl"
SYSTEMS = {"sans_filtre": (ask_baseline, "retrieved_chunks"), "avec_filtre": (ask_relerag, "relevant_chunks")}


def read_jsonl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def with_retries(function, *args, attempts=6, pause=15):
    """Réessaie quand Gemini est surchargé ou que le quota par minute est atteint."""
    for attempt in range(1, attempts + 1):
        try:
            return function(*args)
        except Exception as error:
            if attempt == attempts or getattr(error, "code", None) not in (429, 500, 503, 504):
                raise
            time.sleep(pause * attempt)


def main():
    done = {(row["id"], row["system"]) for row in read_jsonl(ANSWERS)}
    for item in json.loads(QUESTIONS.read_text(encoding="utf-8")):
        for system, (ask, key) in SYSTEMS.items():
            if (item["id"], system) in done:
                continue
            result = with_retries(ask, item["question"])
            append_jsonl(ANSWERS, {
                **item, "system": system, "generator": MODEL_NAME, "answer": result["answer"],
                "chunks": [chunk["text"] for chunk in result[key]],
            })
            print(f"\n[FAIT] {item['id']} {system} : {len(result[key])} chunks", flush=True)


if __name__ == "__main__":
    main()
