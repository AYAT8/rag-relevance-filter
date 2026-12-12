"""Draw a stratified sample of training pairs for blind manual labelling."""

import argparse
import csv
import json
import random

from src.audit_io import read_annotations
from src.config import AUDIT_EXCLUDED_PAIRS, AUDIT_KEY_PATH, AUDIT_N, AUDIT_PATH, PAIRS_DIR, SEED

STRATA = {"positive": 1 / 3, "hard_retrieved": 1 / 3, "same_thread_question": 1 / 6, "random": 1 / 6}


def draw_sample(pairs: list[dict], n: int) -> list[dict]:
    """Seeded stratified sample by pair type, shuffled so that the order reveals nothing."""
    rng = random.Random(SEED)
    sample = []
    for pair_type, share in STRATA.items():
        stratum = sorted((p for p in pairs if p["pair_type"] == pair_type), key=lambda p: p["pair_id"])
        sample += rng.sample(stratum, round(n * share))
    rng.shuffle(sample)
    return sample


def spreadsheet_safe(text: str) -> str:
    """Keep spreadsheets from reading a text that starts like a formula."""
    return f" {text}" if text[:1] in "=+-@" else text


def main(force: bool) -> None:
    """Write the blind annotation sheet and the separate key."""
    if AUDIT_PATH.exists():
        if any(row["human_label"] for row in read_annotations(AUDIT_PATH)):
            raise SystemExit(f"{AUDIT_PATH.name} already contains human labels; move it away to draw a new sample")
        if not force:
            print(f"{AUDIT_PATH.name} exists, skipping (use --force to redraw)")
            return
    with (PAIRS_DIR / "train.jsonl").open(encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f]
    sample = draw_sample([p for p in pairs if p["pair_id"] not in AUDIT_EXCLUDED_PAIRS], AUDIT_N)
    with AUDIT_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id", "query", "chunk_text", "human_label", "comment"])
        writer.writerows(
            [p["pair_id"], spreadsheet_safe(p["query"]), spreadsheet_safe(p["text"]), "", ""] for p in sample
        )
    with AUDIT_KEY_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id", "pair_type", "label", "query_source"])
        writer.writerows([p["pair_id"], p["pair_type"], p["label"], p["query_source"]] for p in sample)
    print(f"{len(sample)} pairs written to {AUDIT_PATH.name}; key in {AUDIT_KEY_PATH.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="redraw the sample if nothing is annotated yet")
    main(parser.parse_args().force)
