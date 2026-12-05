from src.text_utils import normalize_whitespace, strip_latex_artifacts, word_count


def test_strip_latex_simple():
    assert strip_latex_artifacts("a {\\displaystyle x+y} b") == "a  b"


def test_strip_latex_nested_braces():
    text = "loss {\\displaystyle \\sum _{i=1}^{n}{\\frac {1}{n}}(y_{i}-{\\hat {y}}_{i})^{2}} end"
    assert strip_latex_artifacts(text) == "loss  end"


def test_strip_latex_textstyle_and_multiple_blocks():
    text = "{\\textstyle a_{1}} mid {\\displaystyle {b}} tail"
    assert strip_latex_artifacts(text) == " mid  tail"


def test_strip_latex_escaped_brace():
    assert strip_latex_artifacts("x {\\displaystyle \\{a\\}} y") == "x  y"


def test_strip_latex_unbalanced_drops_rest():
    assert strip_latex_artifacts("keep {\\displaystyle {a") == "keep "


def test_strip_latex_no_marker():
    assert strip_latex_artifacts("plain {text}") == "plain {text}"


def test_normalize_whitespace():
    text = "  a \t b c \n\n\n\n  d  \n"
    assert normalize_whitespace(text) == "a b c\n\nd"


def test_word_count():
    assert word_count("  one two\nthree\t four ") == 4
    assert word_count("") == 0
