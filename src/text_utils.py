"""Text cleaning helpers shared by the ingestion scripts."""

import re

LATEX_MARKERS = ("{\\displaystyle", "{\\textstyle")

_INLINE_SPACE = re.compile(r"[^\S\n]+")
_MANY_NEWLINES = re.compile(r"\n{3,}")
_WORD = re.compile(r"\S+")


def _matching_brace(text: str, start: int) -> int:
    """Return the index just after the brace closing the one at `start`, or len(text)."""
    depth = 0
    i = start
    while i < len(text):
        char = text[i]
        if char == "\\":
            i += 2  # escaped character such as \{ does not count
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return len(text)


def strip_latex_artifacts(text: str) -> str:
    """Remove {\\displaystyle ...} and {\\textstyle ...} blocks, nested braces included."""
    pieces = []
    pos = 0
    while True:
        starts = [i for i in (text.find(m, pos) for m in LATEX_MARKERS) if i != -1]
        if not starts:
            pieces.append(text[pos:])
            return "".join(pieces)
        start = min(starts)
        pieces.append(text[pos:start])
        pos = _matching_brace(text, start)


def normalize_whitespace(text: str) -> str:
    """Collapse runs of spaces, strip lines and keep at most one blank line between paragraphs."""
    text = _INLINE_SPACE.sub(" ", text)
    lines = [line.strip() for line in text.split("\n")]
    return _MANY_NEWLINES.sub("\n\n", "\n".join(lines)).strip()


def word_count(text: str) -> int:
    """Count whitespace-separated tokens."""
    return len(_WORD.findall(text))
