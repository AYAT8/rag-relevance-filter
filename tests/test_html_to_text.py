from src.text_utils import html_to_text


def test_code_block_keeps_lines_and_indentation():
    html = "<p>Try:</p><pre><code>def f(x):\n    return x  * 2\n</code></pre>"
    assert html_to_text(html, 30) == "Try:\n\n[CODE]\ndef f(x):\n    return x  * 2\n[/CODE]"


def test_code_block_truncated():
    code = "\n".join(f"line{i}" for i in range(10))
    text = html_to_text(f"<pre><code>{code}</code></pre>", 3)
    assert text == "[CODE]\nline0\nline1\nline2\n...\n[/CODE]"


def test_inline_code_backticks():
    assert html_to_text("<p>Call <code>df.head()</code> first.</p>", 30) == "Call `df.head()` first."


def test_link_replaced_by_text():
    assert html_to_text('<p>See <a href="https://x.org/doc">the docs</a>.</p>', 30) == "See the docs."


def test_list_items():
    html = "<p>Steps:</p><ul><li>scale</li><li>fit <b>model</b></li></ul><p>Done.</p>"
    assert html_to_text(html, 30) == "Steps:\n\n- scale\n- fit model\n\nDone."


def test_html_entities_decoded():
    assert html_to_text("<p>a &lt; b &amp;&amp; c &gt; d&nbsp;e</p>", 30) == "a < b && c > d e"


def test_bare_urls_removed():
    html = "<p>Data at https://example.com/data.csv and www.example.org today.</p>"
    assert html_to_text(html, 30) == "Data at and today."


def test_image_removed_and_paragraphs_kept():
    html = '<p>First.</p><img src="a.png" alt="plot"><blockquote><p>Quoted.</p></blockquote><h2>Title</h2>'
    assert html_to_text(html, 30) == "First.\n\nQuoted.\n\nTitle"
