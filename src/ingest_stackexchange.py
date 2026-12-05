"""Download the Data Science Stack Exchange dump and build clean Q&A threads."""

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import py7zr
import requests
from lxml import etree
from tqdm import tqdm

from src.config import (
    INTERIM,
    RAW,
    SE_DUMP_URL,
    SE_MAX_CODE_LINES,
    SE_MAX_OTHER_ANSWERS,
    SE_MIN_ACCEPTED_WORDS,
    SE_MIN_SCORE,
    SE_N_THREADS,
    SE_SITE,
    USER_AGENT,
)
from src.text_utils import html_to_text, word_count

RAW_DIR = RAW / "stackexchange"
ARCHIVE = RAW_DIR / f"{SE_SITE}.7z"
POSTS_XML = RAW_DIR / "Posts.xml"
OUTPUT = INTERIM / "se_threads.jsonl"
STATS = INTERIM / "se_stats.json"

ROLES = ("question", "accepted_answer", "other_answer")
_TAG = re.compile(r"[^|<>]+")


def download(force: bool) -> None:
    """Stream the dump archive to disk unless a non-empty copy exists."""
    if ARCHIVE.exists() and ARCHIVE.stat().st_size > 0 and not force:
        print(f"archive present: {ARCHIVE.name} ({ARCHIVE.stat().st_size / 1e6:.1f} MB)")
        return
    partial = ARCHIVE.with_suffix(".7z.part")
    with requests.get(SE_DUMP_URL, headers={"User-Agent": USER_AGENT}, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("Content-Length", 0))
        print(f"downloading {total / 1e6:.1f} MB, last modified {response.headers.get('Last-Modified')}")
        with partial.open("wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc="dump") as bar:
            for block in response.iter_content(chunk_size=1 << 20):
                f.write(block)
                bar.update(len(block))
    partial.replace(ARCHIVE)


def extract_posts(force: bool) -> None:
    """Extract Posts.xml only from the archive."""
    if POSTS_XML.exists() and not force:
        return
    with py7zr.SevenZipFile(ARCHIVE, mode="r") as archive:
        archive.extract(path=RAW_DIR, targets=["Posts.xml"])


def parse_tags(raw: str) -> list[str]:
    """Parse tags written as |a|b| or <a><b>."""
    return _TAG.findall(raw or "")


def parse_posts(path: Path) -> tuple[dict[int, dict], dict[int, list[dict]]]:
    """Stream Posts.xml into questions by id and answers grouped by parent id."""
    questions: dict[int, dict] = {}
    answers: dict[int, list[dict]] = defaultdict(list)
    for _, elem in tqdm(etree.iterparse(str(path), events=("end",), tag="row"), desc="posts", unit=" rows"):
        attrs = elem.attrib
        post_type = attrs.get("PostTypeId")
        if post_type == "1":
            questions[int(attrs["Id"])] = {
                "id": int(attrs["Id"]),
                "title": attrs.get("Title", ""),
                "body": attrs.get("Body", ""),
                "tags": parse_tags(attrs.get("Tags")),
                "score": int(attrs.get("Score", 0)),
                "views": int(attrs.get("ViewCount", 0)),
                "accepted_id": int(attrs["AcceptedAnswerId"]) if "AcceptedAnswerId" in attrs else None,
                "closed": "ClosedDate" in attrs,
                "created": attrs.get("CreationDate", ""),
            }
        elif post_type == "2":
            answers[int(attrs["ParentId"])].append({
                "id": int(attrs["Id"]),
                "body": attrs.get("Body", ""),
                "score": int(attrs.get("Score", 0)),
                "created": attrs.get("CreationDate", ""),
            })
        elem.clear()
        while elem.getprevious() is not None:
            del elem.getparent()[0]
    return questions, answers


def make_post(post_id: int, role: str, score: int, html: str) -> dict:
    """Clean one post body into the output post format."""
    text = html_to_text(html, SE_MAX_CODE_LINES)
    return {
        "post_id": post_id,
        "role": role,
        "score": score,
        "text": text,
        "n_words": word_count(text),
        "has_code": "[CODE]" in text,
    }


def select_candidates(
    questions: dict[int, dict], answers: dict[int, list[dict]], excluded: Counter
) -> list[tuple[dict, dict]]:
    """Apply the thread filters; return (question, cleaned accepted answer) pairs."""
    candidates = []
    for question in questions.values():
        if question["closed"]:
            excluded["closed"] += 1
            continue
        if question["score"] < SE_MIN_SCORE:
            excluded["low_score"] += 1
            continue
        accepted = next((a for a in answers.get(question["id"], []) if a["id"] == question["accepted_id"]), None)
        if accepted is None:
            excluded["no_accepted_answer"] += 1
            continue
        post = make_post(accepted["id"], "accepted_answer", accepted["score"], accepted["body"])
        if post["n_words"] < SE_MIN_ACCEPTED_WORDS:
            excluded["accepted_too_short"] += 1
            continue
        candidates.append((question, post))
    candidates.sort(key=lambda c: (-c[0]["score"], -c[0]["views"], c[0]["id"]))
    return candidates


def build_thread(question: dict, accepted: dict, answers: list[dict]) -> dict:
    """Assemble the question, accepted answer and top other answers into a thread."""
    others = sorted(
        (a for a in answers if a["id"] != accepted["post_id"]),
        key=lambda a: (-a["score"], a["created"], a["id"]),
    )[:SE_MAX_OTHER_ANSWERS]
    title = html_to_text(question["title"], SE_MAX_CODE_LINES)
    posts = [make_post(question["id"], "question", question["score"], question["body"]), accepted]
    posts += [make_post(a["id"], "other_answer", a["score"], a["body"]) for a in others]
    return {
        "doc_id": f"se::{question['id']}",
        "source_type": "forum",
        "url": f"https://{SE_SITE}/q/{question['id']}",
        "title": title,
        "tags": question["tags"],
        "creation_date": question["created"],
        "accepted_answer_id": accepted["post_id"],
        "posts": posts,
    }


def compute_stats(n_questions: int, excluded: Counter, n_candidates: int, threads: list[dict]) -> dict:
    """Summarise filtering, length, code and tag statistics."""
    posts = [p for t in threads for p in t["posts"]]
    words_by_role = {}
    for role in ROLES:
        lengths = [p["n_words"] for p in posts if p["role"] == role]
        words_by_role[role] = {
            "count": len(lengths),
            "min": min(lengths, default=0),
            "median": statistics.median(lengths) if lengths else 0,
            "max": max(lengths, default=0),
        }
    tags = Counter(tag for t in threads for tag in t["tags"])
    return {
        "questions_in_dump": n_questions,
        "excluded": dict(sorted(excluded.items())),
        "passed_filters": n_candidates,
        "kept": len(threads),
        "mean_answers_per_thread": round((len(posts) - len(threads)) / len(threads), 2) if threads else 0,
        "words_by_role": words_by_role,
        "pct_posts_with_code": round(100 * sum(p["has_code"] for p in posts) / len(posts), 1) if posts else 0,
        "top_tags": dict(tags.most_common(20)),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write rows as JSON lines."""
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(limit: int | None, force: bool) -> None:
    """Run download, extraction, parsing, selection and statistics."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM.mkdir(parents=True, exist_ok=True)
    download(force)
    extract_posts(force)

    questions, answers = parse_posts(POSTS_XML)
    excluded: Counter = Counter()
    candidates = select_candidates(questions, answers, excluded)
    n_keep = min(SE_N_THREADS, limit) if limit is not None else SE_N_THREADS
    threads = [build_thread(q, accepted, answers[q["id"]]) for q, accepted in tqdm(candidates[:n_keep], desc="threads")]

    write_jsonl(OUTPUT, threads)
    stats = compute_stats(len(questions), excluded, len(candidates), threads)
    STATS.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="keep only the top N threads")
    parser.add_argument("--force", action="store_true", help="re-download and re-extract the dump")
    args = parser.parse_args()
    main(args.limit, args.force)
