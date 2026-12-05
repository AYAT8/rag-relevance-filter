"""Text cleaning helpers shared by the ingestion scripts."""

import re

from bs4 import BeautifulSoup

LATEX_MARKERS = ("{\\displaystyle", "{\\textstyle")
BLOCK_TAGS = ("p", "blockquote", "h1", "h2", "h3", "h4", "h5", "h6")

_BARE_URL = re.compile(r"(?:https?://|www\.)\S+")
_CODE_PLACEHOLDER = re.compile(r"\x00CODE(\d+)\x00")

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


def _format_code_block(code: str, max_code_lines: int) -> str:
    """Wrap a code block in [CODE] markers, truncated to max_code_lines lines."""
    lines = code.strip("\n").split("\n")
    lines = [line.rstrip() for line in lines]
    if len(lines) > max_code_lines:
        lines = lines[:max_code_lines] + ["..."]
    return "[CODE]\n" + "\n".join(lines) + "\n[/CODE]"


def html_to_text(html: str, max_code_lines: int) -> str:
    """Convert a Stack Exchange post body to plain text with [CODE] blocks."""
    soup = BeautifulSoup(html, "lxml")
    for img in soup.find_all("img"):
        img.decompose()

    # Code blocks are swapped for placeholders so whitespace cleaning keeps their indentation.
    code_blocks = []
    for pre in soup.find_all("pre"):
        code_blocks.append(_format_code_block(pre.get_text(), max_code_lines))
        pre.replace_with(f"\n\n\x00CODE{len(code_blocks) - 1}\x00\n\n")
    for code in soup.find_all("code"):
        code.replace_with(f"`{code.get_text()}`")
    for link in soup.find_all("a"):
        link.replace_with(link.get_text())
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for item in soup.find_all("li"):
        item.insert_before("\n- ")
    for block in soup.find_all(BLOCK_TAGS + ("ul", "ol")):
        block.insert_before("\n\n")
        block.insert_after("\n\n")

    text = _BARE_URL.sub("", soup.get_text())
    text = normalize_whitespace(text)
    return _CODE_PLACEHOLDER.sub(lambda m: code_blocks[int(m.group(1))], text)
