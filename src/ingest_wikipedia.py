"""Collect and clean English Wikipedia articles from the configured ML categories."""

import argparse
import json
import re
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

from src.config import (
    INTERIM,
    RAW,
    USER_AGENT,
    WIKI_API_URL,
    WIKI_CATEGORIES,
    WIKI_MIN_WORDS,
)
from src.text_utils import normalize_whitespace, strip_latex_artifacts, word_count

RAW_DIR = RAW / "wikipedia"
CATEGORIES_CACHE = RAW_DIR / "categories.json"
PAGES_CACHE = RAW_DIR / "pages.jsonl"
OUTPUT = INTERIM / "wiki.jsonl"
STATS = INTERIM / "wiki_stats.json"

REQUEST_PAUSE = 0.2
MAXLAG = 5
MAX_LAG_RETRIES = 5

EXCLUDED_PREFIXES = ("List of", "Outline of", "Timeline of", "Glossary of", "Index of", "Comparison of")
EXCLUDED_CATEGORY_MARKERS = ("births", "deaths", "living people", "disambiguation")
DROPPED_SECTIONS = {
    "see also", "references", "external links", "further reading",
    "notes", "bibliography", "sources", "citations",
}
HEADING = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$")


def make_session() -> requests.Session:
    """Build an HTTP session with the project User-Agent and retries on 429/5xx."""
    retry = Retry(
        total=5,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        respect_retry_after_header=True,
    )
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def api_get(session: requests.Session, params: dict) -> dict:
    """Call the MediaWiki API, waiting and retrying when the servers report lag."""
    query = {"action": "query", "format": "json", "formatversion": 2, "maxlag": MAXLAG, **params}
    for _ in range(MAX_LAG_RETRIES):
        response = session.get(WIKI_API_URL, params=query, timeout=30)
        response.raise_for_status()
        data = response.json()
        time.sleep(REQUEST_PAUSE)
        error = data.get("error")
        if error is None:
            return data
        if error.get("code") != "maxlag":
            raise RuntimeError(f"API error: {error}")
        time.sleep(int(response.headers.get("Retry-After", MAXLAG)))
    raise RuntimeError("API still lagged after retries")


def category_members(session: requests.Session, category: str) -> list[str]:
    """List all article titles of a category, following cmcontinue."""
    params = {
        "list": "categorymembers",
        "cmtitle": f"Category:{category}",
        "cmtype": "page",
        "cmnamespace": 0,
        "cmlimit": "max",
    }
    titles = []
    while True:
        data = api_get(session, params)
        titles += [m["title"] for m in data["query"]["categorymembers"]]
        if "continue" not in data:
            return titles
        params["cmcontinue"] = data["continue"]["cmcontinue"]


def collect_titles(session: requests.Session, force: bool) -> dict[str, list[str]]:
    """Map each title to its source categories, using the local cache when present."""
    if CATEGORIES_CACHE.exists() and not force:
        return json.loads(CATEGORIES_CACHE.read_text(encoding="utf-8"))
    sources: dict[str, list[str]] = {}
    for category in WIKI_CATEGORIES:
        for title in category_members(session, category):
            sources.setdefault(title, []).append(category)
    sources = dict(sorted(sources.items()))
    CATEGORIES_CACHE.write_text(json.dumps(sources, indent=1, ensure_ascii=False), encoding="utf-8")
    return sources


def fetch_page(session: requests.Session, title: str) -> dict:
    """Fetch the plain-text extract, URL and visible categories of one article."""
    data = api_get(session, {
        "titles": title,
        "prop": "extracts|info|categories",
        "explaintext": 1,
        "exsectionformat": "wiki",
        "inprop": "url",
        "clshow": "!hidden",
        "cllimit": "max",
        "redirects": 1,
    })
    return data["query"]["pages"][0]


def load_cache() -> dict[str, dict]:
    """Read cached raw pages keyed by requested title."""
    if not PAGES_CACHE.exists():
        return {}
    with PAGES_CACHE.open(encoding="utf-8") as f:
        records = (json.loads(line) for line in f if line.strip())
        return {r["title"]: r for r in records}


def fetch_missing(session: requests.Session, titles: list[str], cache: dict[str, dict]) -> int:
    """Fetch titles absent from the cache, appending each response; return the error count."""
    errors = 0
    todo = [t for t in titles if t not in cache]
    with PAGES_CACHE.open("a", encoding="utf-8") as f:
        for title in tqdm(todo, desc="pages"):
            try:
                page = fetch_page(session, title)
            except (requests.RequestException, RuntimeError, KeyError) as exc:
                tqdm.write(f"error on {title!r}: {exc}")
                errors += 1
                continue
            record = {
                "title": title,
                "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "page": page,
            }
            cache[title] = record
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
    return errors


def split_sections(extract: str) -> list[dict]:
    """Split a wiki-formatted extract into cleaned sections, dropping reference-like ones."""
    sections = [{"heading": "Introduction", "level": 1, "lines": []}]
    for line in extract.split("\n"):
        match = HEADING.match(line)
        if match:
            sections.append({"heading": match.group(2), "level": len(match.group(1)), "lines": []})
        else:
            sections[-1]["lines"].append(line)

    kept = []
    drop_level = None
    for section in sections:
        if drop_level is not None and section["level"] > drop_level:
            continue
        drop_level = None
        if section["heading"].lower() in DROPPED_SECTIONS:
            drop_level = section["level"]
            continue
        text = normalize_whitespace(strip_latex_artifacts("\n".join(section["lines"])))
        if text:
            kept.append({"heading": section["heading"], "text": text})
    return kept


def is_biography_or_disambiguation(page: dict) -> bool:
    """True when a visible category marks a biography or a disambiguation page."""
    names = [c["title"].lower() for c in page.get("categories", [])]
    return any(marker in name for name in names for marker in EXCLUDED_CATEGORY_MARKERS)


def build_document(record: dict, categories: list[str]) -> dict:
    """Turn a cached API record into an output document."""
    page = record["page"]
    sections = split_sections(page.get("extract", ""))
    text = "\n\n".join(s["text"] for s in sections)
    return {
        "doc_id": f"wiki::{page['pageid']}",
        "source_type": "article",
        "title": page["title"],
        "url": page["fullurl"],
        "source_categories": categories,
        "sections": sections,
        "text": text,
        "n_words": word_count(text),
        "retrieved_at": record["retrieved_at"],
    }


def process(titles: list[str], sources: dict[str, list[str]], cache: dict[str, dict]) -> tuple[list[dict], Counter]:
    """Filter and clean cached pages; return kept documents and exclusion counts."""
    excluded: Counter = Counter()
    docs: dict[str, dict] = {}
    for title in titles:
        record = cache.get(title)
        if record is None or record["page"].get("missing") or "extract" not in record["page"]:
            excluded["error"] += 1
            continue
        if is_biography_or_disambiguation(record["page"]):
            excluded["biography_or_disambiguation"] += 1
            continue
        doc = build_document(record, sources[title])
        if doc["n_words"] < WIKI_MIN_WORDS:
            excluded["too_short"] += 1
            continue
        if doc["doc_id"] in docs:  # two titles redirecting to the same page
            merged = docs[doc["doc_id"]]["source_categories"] + doc["source_categories"]
            docs[doc["doc_id"]]["source_categories"] = sorted(set(merged))
            excluded["duplicate_redirect"] += 1
            continue
        docs[doc["doc_id"]] = doc
    return list(docs.values()), excluded


def compute_stats(n_titles: int, excluded: Counter, docs: list[dict]) -> dict:
    """Summarise collection, exclusion and length statistics."""
    lengths = [d["n_words"] for d in docs]
    per_category = Counter(c for d in docs for c in d["source_categories"])
    return {
        "titles_collected": n_titles,
        "excluded": dict(sorted(excluded.items())),
        "kept": len(docs),
        "n_words": {
            "min": min(lengths, default=0),
            "median": statistics.median(lengths) if lengths else 0,
            "max": max(lengths, default=0),
        },
        "kept_per_source_category": {c: per_category[c] for c in WIKI_CATEGORIES},
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write rows as JSON lines."""
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(limit: int | None, force: bool) -> None:
    """Run collection, fetching, cleaning and statistics."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM.mkdir(parents=True, exist_ok=True)
    if force:
        PAGES_CACHE.unlink(missing_ok=True)

    session = make_session()
    sources = collect_titles(session, force)
    n_titles = len(sources)
    excluded: Counter = Counter()
    titles = []
    for title in sources:
        if title.startswith(EXCLUDED_PREFIXES):
            excluded["prefix"] += 1
        else:
            titles.append(title)
    if limit is not None:
        titles = titles[:limit]

    cache = load_cache()
    fetch_missing(session, titles, cache)
    docs, process_excluded = process(titles, sources, cache)
    excluded.update(process_excluded)

    write_jsonl(OUTPUT, docs)
    stats = compute_stats(n_titles, excluded, docs)
    STATS.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="process only the first N titles")
    parser.add_argument("--force", action="store_true", help="refetch categories and pages")
    args = parser.parse_args()
    main(args.limit, args.force)
