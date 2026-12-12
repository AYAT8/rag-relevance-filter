"""Compare the LLM judge with the automatic labels and update the data card."""

import argparse
import re

from sklearn.metrics import cohen_kappa_score

from src.audit_io import read_judgements, read_sheet
from src.config import AUDIT_JUDGE_PATH, AUDIT_KEY_PATH, DATA_CARD_PATH, JUDGE_MODEL

_AUDIT_BLOCK = re.compile(r"(<!-- audit:start -->\n).*?(<!-- audit:end -->)", re.DOTALL)


def join_labels(judgements: dict[str, dict], key: list[dict]) -> list[dict]:
    """Attach the judge label to every pair of the key; fail if some pairs are not judged."""
    missing = [row["pair_id"] for row in key if row["pair_id"] not in judgements]
    if missing:
        raise SystemExit(f"{len(missing)} pairs not judged yet, run src.judge_audit: {missing[:5]}")
    return [
        {"pair_type": row["pair_type"], "query_source": row["query_source"], "auto": int(row["label"]),
         "judge": judgements[row["pair_id"]]["label"]}
        for row in key
    ]


def audit_metrics(rows: list[dict]) -> dict:
    """Agreement, Cohen's kappa and disagreements per pair type and query source."""
    disagreements: dict[tuple[str, str], list[int]] = {}
    for row in rows:
        for source in ("all", row["query_source"]):
            disagreements.setdefault((row["pair_type"], source), []).append(int(row["auto"] != row["judge"]))
    return {
        "n": len(rows),
        "agreement": sum(r["auto"] == r["judge"] for r in rows) / len(rows),
        "kappa": float(cohen_kappa_score([r["auto"] for r in rows], [r["judge"] for r in rows])),
        "disagreements": {k: (sum(v), len(v)) for k, v in sorted(disagreements.items())},
    }


def render(metrics: dict) -> str:
    """Markdown summary of the comparison."""
    lines = [
        f"{metrics['n']} training pairs judged by `{JUDGE_MODEL}`. Agreement with the automatic labels: "
        f"{metrics['agreement']:.1%}; Cohen's kappa: {metrics['kappa']:.3f}.",
        "",
        "| Pair type | Queries | Pairs | Disagreements | Rate |",
        "|---|---|---|---|---|",
    ]
    for (pair_type, source), (wrong, total) in metrics["disagreements"].items():
        lines.append(f"| `{pair_type}` | {source} | {total} | {wrong} | {wrong / total:.1%} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Score the judged audit and write the result between the data card markers."""
    summary = render(audit_metrics(join_labels(read_judgements(AUDIT_JUDGE_PATH), read_sheet(AUDIT_KEY_PATH))))
    card = DATA_CARD_PATH.read_text(encoding="utf-8")
    if not _AUDIT_BLOCK.search(card):
        raise SystemExit(f"audit markers not found in {DATA_CARD_PATH.name}")
    DATA_CARD_PATH.write_text(_AUDIT_BLOCK.sub(lambda m: m[1] + summary + m[2], card), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
