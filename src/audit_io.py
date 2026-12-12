"""Reading of the audit sheet, its key and the LLM judgements."""

import csv
import json
from pathlib import Path


def read_sheet(path: Path) -> list[dict]:
    """Rows of an audit CSV file."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_judgements(path: Path) -> dict[str, dict]:
    """Judgements by pair id; a truncated last line is ignored."""
    if not path.exists():
        return {}
    judgements = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        judgements[row["pair_id"]] = row
    return judgements
