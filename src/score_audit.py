"""Compare human audit labels with automatic labels and update the data card."""

import argparse
import re

from sklearn.metrics import cohen_kappa_score

from src.audit_io import read_annotations
from src.config import AUDIT_KEY_PATH, AUDIT_PATH, DATA_CARD_PATH

_AUDIT_BLOCK = re.compile(r"(<!-- audit:start -->\n).*?(<!-- audit:end -->)", re.DOTALL)


def join_labels(annotations: list[dict], key: list[dict]) -> list[dict]:
    """Attach the automatic label to every annotated row; fail on missing or invalid labels."""
    by_id = {row["pair_id"]: row for row in key}
    invalid = [row["pair_id"] for row in annotations if row["human_label"].strip() not in ("0", "1")]
    if invalid or {row["pair_id"] for row in annotations} != set(by_id):
        raise SystemExit(f"{len(invalid)} rows without a 0/1 human_label, or rows that do not match the key: {invalid[:5]}")
    return [
        {"pair_type": by_id[row["pair_id"]]["pair_type"], "auto": int(by_id[row["pair_id"]]["label"]),
         "human": int(row["human_label"])}
        for row in annotations
    ]


def audit_metrics(rows: list[dict]) -> dict:
    """Agreement, Cohen's kappa and label error rate per pair type."""
    errors: dict[str, list[int]] = {}
    for row in rows:
        errors.setdefault(row["pair_type"], []).append(int(row["auto"] != row["human"]))
    return {
        "n": len(rows),
        "agreement": sum(r["auto"] == r["human"] for r in rows) / len(rows),
        "kappa": float(cohen_kappa_score([r["auto"] for r in rows], [r["human"] for r in rows])),
        "error_by_type": {t: (sum(e), len(e)) for t, e in errors.items()},
    }


def render(metrics: dict) -> str:
    """Markdown summary of the audit."""
    lines = [
        f"{metrics['n']} training pairs labelled blind. Agreement with the automatic labels: "
        f"{metrics['agreement']:.1%}; Cohen's kappa: {metrics['kappa']:.3f}.",
        "",
        "| Pair type | Pairs | Label errors | Error rate |",
        "|---|---|---|---|",
    ]
    for pair_type, (wrong, total) in metrics["error_by_type"].items():
        lines.append(f"| {pair_type} | {total} | {wrong} | {wrong / total:.1%} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Score the completed audit and write the result between the data card markers."""
    summary = render(audit_metrics(join_labels(read_annotations(AUDIT_PATH), read_annotations(AUDIT_KEY_PATH))))
    card = DATA_CARD_PATH.read_text(encoding="utf-8")
    if not _AUDIT_BLOCK.search(card):
        raise SystemExit(f"audit markers not found in {DATA_CARD_PATH.name}")
    DATA_CARD_PATH.write_text(_AUDIT_BLOCK.sub(lambda m: m[1] + summary + m[2], card), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
