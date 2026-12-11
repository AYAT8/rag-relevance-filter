"""Reading of audit CSV files, including copies re-saved by a spreadsheet."""

import csv
import io
from pathlib import Path


def read_annotations(path: Path) -> list[dict]:
    """Read a CSV saved as UTF-8 or Windows-1252, with commas or semicolons."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    header = text.split("\n", 1)[0]
    delimiter = ";" if header.count(";") > header.count(",") else ","
    return list(csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter))
