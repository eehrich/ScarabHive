"""Tests for the central Markdown → HTML renderer (agent_system.utils.markdown_render).

Shared by the debate forum, the help viewer and ``agent-cli --color html``.
"""
import time
from html import escape

import pytest

from agent_system.utils import markdown_render
from agent_system.utils.markdown_render import (
    extract_markdown_content,
    markdown_to_html,
)


def test_basic_elements():
    html = markdown_to_html("# Titel\n\nEin **fetter** Text mit `code`.")
    assert "<h1>Titel</h1>" in html
    assert "<strong>fetter</strong>" in html
    assert "<code>code</code>" in html


def test_lists():
    html = markdown_to_html("- eins\n- zwei\n- drei")
    assert html.count("<li>") == 3


def test_fenced_code_has_prism_language_class():
    html = markdown_to_html("```python\ndef f():\n    return 1\n```")
    # the class Prism.highlightAllUnder colours by
    assert '<pre><code class="language-python">' in html


def test_an_answer_cut_off_in_its_code_shows_the_code_as_code():
    html = markdown_to_html("Intro\n\n```python\n" + "x = 1\n" * 2000)
    assert html.rstrip().endswith("</code></pre>") and "<br" not in html
    # a line that only starts like the fence does not close it
    html = markdown_to_html("```\n```python\ncode")
    assert html.count("<pre>") == 1 and "```python\ncode" in html


def test_tables_without_inline_styles():
    html = markdown_to_html("| A | B |\n|:--|--:|\n| 1 | 2 |")
    assert "<table>" in html and "<th" in html
    # a column's alignment comes as an inline style, which the page's CSS has to decide
    assert "style=" not in html


def test_nested_lists_of_two_spaces_and_code_in_an_item_are_read_as_the_chat_reads_them():
    html = markdown_to_html("- a\n  - b\n    - c\n- d\n\n1. Install:\n   ```bash\n   pip install x\n   ```\n2. ~~Done~~")
    assert html == ("<ul>\n<li>a\n<ul>\n<li>b\n<ul>\n<li>c</li>\n</ul>\n</li>\n</ul>\n</li>\n<li>d</li>\n</ul>\n"
                    '<ol>\n<li>Install:<pre><code class="language-bash">pip install x\n</code></pre>\n</li>\n'
                    "<li><s>Done</s></li>\n</ol>")


@pytest.mark.parametrize("text, html", [
    ("The plan - as agreed - is good.", "<p>The plan - as agreed - is good.</p>"),
    ("Compute `a - b - c` now.", "<p>Compute <code>a - b - c</code> now.</p>"),
    ('[x](http://a.example "one - two - three")', '<p><a href="http://a.example" title="one - two - three">x</a></p>'),
    ("Intro\n- a\n- b", "<p>Intro</p>\n<ul>\n<li>a</li>\n<li>b</li>\n</ul>"),
])
def test_only_a_list_becomes_a_list(text, html):
    assert markdown_to_html(text) == html


def test_deeply_nested_items_are_all_shown():
    html = markdown_to_html("\n".join("  " * depth + f"- level {depth}" for depth in range(14)))
    assert html.count("<li>") == 14 and "level 13" in html


@pytest.mark.parametrize("piece, end, size", [
    ("![", "", 60_000), ("[" + "*a" * 50, "", 60_000), ("*a_", "", 120_000), ("<![CDATA[", "", 100_000),
    ("<?", "", 60_000), ("<!--", "x--->", 40_000),  # what markdown-it's own pattern does not take for an end
])
def test_a_text_that_repeats_itself_is_rendered_in_seconds(piece, end, size):
    text = piece * (size // len(piece)) + end
    begun = time.process_time()
    html = markdown_to_html(text)
    assert time.process_time() - begun < 8
    if not end and "*" not in piece:  # a comment is not shown, emphasis has tags
        assert html == f"<p>{escape(text, quote=False)}</p>"


@pytest.mark.parametrize("text, html", [
    ("a <!-- b --> c <!-- d", "a  c &lt;!-- d"),
    ("a <!-- b -- > c -->d", "a d"),
    ("a <? b `<!--` c ?> d <!-- e", "a &lt;? b `&lt;!--` c ?&gt; d &lt;!-- e"),
    ("a <![CDATA[ b <br> *c*", "a &lt;![CDATA[ b <br> <em>c</em>"),
    ("a `<!--` b <!DOCTYPE c", "a <code>&lt;!--</code> b &lt;!DOCTYPE c"),
    ("a [ <!-- b --> c <!-- d", "a [  c &lt;!-- d"),  # the search for a "]" meets the second one first
    ("a <!-- b [c](d)\n\ne --> f", "a &lt;!-- b <a href=\"d\">c</a></p>\n<p>e --&gt; f"),  # an end in another paragraph
])
def test_markup_that_nothing_ends_is_text_and_the_markdown_behind_it_works(text, html):
    assert markdown_to_html(text) == f"<p>{html}</p>"


def test_the_search_for_a_links_end_has_a_limit_that_a_document_does_not_reach(monkeypatch):
    text = "[a *b* `c` [d]](e) and x[0]\n" * 3000
    assert markdown_to_html(text).count('<a href="e">') == 3000
    monkeypatch.setattr(markdown_render, "_MAX_LABEL_TOKENS", 100)
    html = markdown_to_html(text)  # each text counts from the start
    assert 0 < html.count('<a href="e">') < 100 and html.endswith("[a <em>b</em> <code>c</code> [d]](e) and x[0]</p>")


def test_a_text_too_long_to_render_is_shown_as_it_is(monkeypatch):
    monkeypatch.setattr(markdown_render, "MAX_CHARS", 20)
    assert markdown_to_html("*a* <b> & c\n" + "d" * 9) == "<pre>*a* &lt;b&gt; &amp; c\nddddddddd</pre>"
    assert markdown_to_html("*a* <script> & c\nddd") == "<p><em>a</em>  &amp; c<br>\nddd</p>"


def test_sanitizes_script_and_handlers():
    html = markdown_to_html('<script>alert(1)</script>Hallo **x**')
    assert "<script" not in html
    assert "<strong>x</strong>" in html


def test_empty_or_non_string_returns_none():
    assert markdown_to_html("") is None
    assert markdown_to_html(None) is None
    assert markdown_to_html(123) is None


def test_unwraps_markdown_code_fence():
    wrapped = "```markdown\n# Echt\n```"
    assert extract_markdown_content(wrapped) == "# Echt"
    # and end-to-end the wrapper is not rendered as a code block
    html = markdown_to_html(wrapped)
    assert "<h1>Echt</h1>" in html


def test_a_link_reference_of_one_text_is_unknown_to_the_next():
    """The converter is shared between calls."""
    first = markdown_to_html("[x][ref]\n\n[ref]: https://example.com")
    assert "https://example.com" in first
    # A later message that references [ref] without defining it must NOT resolve.
    second = markdown_to_html("[y][ref]")
    assert "https://example.com" not in second


class TestAllowlistSanitizer:
    """The regex filter only removed event handlers whose value stood in
    quotes: ``<img src=x onerror=alert(1)>`` went through to innerHTML. Model
    answers carry whatever a tool fetched, so the output is now rebuilt from
    an allowlist instead."""

    @pytest.mark.parametrize("payload", [
        "<img src=x onerror=alert(1)>",
        "<svg onload=alert(1)>",
        '<a href="x" onclick=alert(1)>link</a>',
        "<a href=javascript:alert(1)>link</a>",
        '<a href="java\tscript:alert(1)">link</a>',
        '<a href="&#106;avascript:alert(1)">link</a>',
        '<a href="data:text/html,x">link</a>',
        '<iframe src="https://evil.example"></iframe>',
        '<div style="background:url(javascript:alert(1))">x</div>',
        '<code class="language-py onmouseover=alert(1)">x</code>',
    ])
    def test_no_active_markup_survives(self, payload):
        html = markdown_to_html(f"Text {payload} end")

        lowered = html.lower()
        for marker in ("<img", "<svg", "<iframe", " on", "javascript:", "data:", "style="):
            assert marker not in lowered, (marker, html)

    @pytest.mark.parametrize("href", [
        "javascript:alert(1)",
        "java\tscript:alert(1)",
        " JAVASCRIPT:alert(1)",
        "&#106;avascript:alert(1)",
        "vbscript:msgbox(1)",
        "data:text/html,x",
    ])
    def test_a_link_to_a_script_loses_its_target(self, href):
        # Browsers drop tabs and newlines inside a scheme, so "java\tscript:"
        # runs even though the string "javascript:" never appears.
        html = markdown_to_html(f'Text <a href="{href}">link</a> end')

        assert "href" not in html, html
        assert "link" in html

    @pytest.mark.parametrize("target", [
        "javascript:alert(1)", "<java\tscript:alert(1)>", "java&#10;script:alert(1)", "&#x6a;avascript:alert(1)",
        "data:text/html,x", "<vbscript:msgbox(1)>"])
    def test_a_markdown_link_or_image_to_a_script_loses_its_target_too(self, target):
        allowed = markdown_render.DEFAULT_ALLOWED_TAGS | {"img"}
        assert markdown_to_html(f"[x]({target}) ![y]({target})", allowed_tags=allowed) == \
            '<p><a>x</a> <img alt="y"></p>'

    def test_a_target_is_taken_as_written_and_stays_an_attributes_value(self):
        assert markdown_to_html('[x](docs/übersicht.md) [y](<My File.md>) [z](<a" onclick="b>)') == (
            '<p><a href="docs/übersicht.md">x</a> <a href="My File.md">y</a> '
            '<a href="a&quot; onclick=&quot;b">z</a></p>')

    def test_a_web_link_keeps_its_target(self):
        html = markdown_to_html('<a href="https://example.com/a?b=1&c=2">x</a> [y](/rel)')

        assert 'href="https://example.com/a?b=1&amp;c=2"' in html
        assert 'href="/rel"' in html

    def test_what_markdown_writes_passes_the_allowlist(self):
        source = ('# T\n\nA **b** `c` [l](https://example.com "t").\n\n'
                  "| A |\n|---|\n| 1 |\n\n```python\nx = '<b>' + \"q\"\n```\n\n> q")

        assert markdown_to_html(source) == (
            '<h1>T</h1>\n<p>A <strong>b</strong> <code>c</code> <a href="https://example.com" title="t">l</a>.</p>\n'
            "<table>\n<thead>\n<tr>\n<th>A</th>\n</tr>\n</thead>\n<tbody>\n<tr>\n<td>1</td>\n</tr>\n</tbody>\n</table>\n"
            "<pre><code class=\"language-python\">x = '&lt;b&gt;' + &quot;q&quot;\n</code></pre>\n"
            "<blockquote>\n<p>q</p>\n</blockquote>")

    def test_a_placeholder_in_angle_brackets_stays_visible(self):
        html = markdown_to_html("Reicht er DELTA_DOC=<id> weiter?")

        assert "DELTA_DOC=&lt;id&gt;" in html

    def test_an_unclosed_script_does_not_swallow_the_answer(self):
        html = markdown_to_html("Erwähnt <script> im Text und schreibt weiter")

        assert "schreibt weiter" in html
        assert "<script" not in html

    @pytest.mark.parametrize("tag", ["title", "textarea", "iframe", "xmp", "plaintext", "noembed", "noframes", "script",
                                     "style"])
    def test_a_tag_named_in_prose_leaves_the_markdown_behind_it_alone(self, tag):
        """html.parser reads what follows such a tag as plain text up to its end tag, which prose does not have."""
        html = markdown_to_html(f"Use the <{tag}> tag.\n\n**bold** and `code`")

        assert html == "<p>Use the  tag.</p>\n<p><strong>bold</strong> and <code>code</code></p>"

    @pytest.mark.parametrize("tag", ["script", "style"])
    def test_a_script_goes_with_its_content_and_the_next_one_too(self, tag):
        html = markdown_to_html(f"a <{tag}>x &lt; 1</{tag}> b <{tag.upper()}>**y**</{tag.upper()} > c <{tag}> d")

        assert html == "<p>a  b  c  d</p>"

    @pytest.mark.parametrize("tag", ["script", "style"])
    def test_a_self_closed_script_takes_nothing_with_it(self, tag):
        assert markdown_to_html(f"a <{tag}/> b <{tag}>x</{tag}> c") == "<p>a  b  c</p>"

    @pytest.mark.parametrize("tag", ["strong", "code", "h1", "ul", "em"])
    def test_a_self_closed_tag_is_closed(self, tag):
        # HTML knows no self-closed <strong/>: the browser would leave it open over all that follows
        assert markdown_to_html(f"The <{tag}/> tag.") == f"<p>The <{tag}> tag.</{tag}></p>"

    @pytest.mark.parametrize("text", ["<?php echo 1; ?>", "<!DOCTYPE html>", "<![CDATA[x < y]]>"])
    def test_a_declaration_named_in_prose_stays_visible(self, text):
        assert markdown_to_html(f"Write {text} there") == f"<p>Write {escape(text)} there</p>"

    def test_a_tag_named_in_prose_is_closed_within_its_paragraph(self):
        # the page puts several messages side by side: an open tag would take over all that follow
        html = markdown_to_html("Use the <strong> tag.\n\nWrap it in a <table> element.\n\nThen </em> stray.")

        assert html == ("<p>Use the <strong> tag.</strong></p>\n"
                        "<p>Wrap it in a <table> element.</table></p>\n"
                        "<p>Then  stray.</p>")

    def test_a_tag_left_open_at_the_end_is_closed(self):
        from agent_system.utils.markdown_render import _sanitize_html

        assert _sanitize_html("<ul><li><code>x") == "<ul><li><code>x</code></li></ul>"

    def test_the_allowlist_can_be_narrowed(self):
        html = markdown_to_html("| A |\n|---|\n| 1 |\n\n**fett**",
                                allowed_tags={"p", "strong"})

        assert "<table" not in html
        assert "<strong>fett</strong>" in html

    @pytest.mark.parametrize("text, html", [
        ("x<!-->", "<p>x</p>"),  # an empty comment, as a browser reads it
        ("a <!-- --!> b", "<p>a &lt;!-- --!&gt; b</p>"),
        ("Siehe `a;<!-->` hier", "<p>Siehe <code>a;&lt;!--&gt;</code> hier</p>"),
    ])
    def test_a_broken_comment_does_not_hang_the_renderer(self, text, html):
        # In a subprocess: a render that never returns would stall every later test instead of failing this one.
        import subprocess
        import sys
        from pathlib import Path

        src = Path(__file__).resolve().parents[1] / "src"
        code = ("import sys; sys.path.insert(0, sys.argv[1]);"
                "from agent_system.utils.markdown_render import markdown_to_html;"
                "print(markdown_to_html(sys.argv[2]))")
        try:
            done = subprocess.run([sys.executable, "-c", code, str(src), text],
                                  capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            pytest.fail("markdown_to_html did not return")

        assert done.returncode == 0, done.stderr
        assert done.stdout.strip() == html

    def test_a_raw_html_table_stays_a_table(self):
        html = markdown_to_html(
            "Vorher\n\n<table>\n<tr><td>Mo - Fr</td><td>9 - 17 - 18</td></tr>\n</table>\n\nNachher")

        assert "<td>Mo - Fr</td>" in html and "<td>9 - 17 - 18</td>" in html
        assert "<ul>" not in html
        assert "<p><table>" not in html
        assert "<br>" not in html.split("<table>")[1].split("</table>")[0]

    def test_markup_the_parser_rejects_comes_back_as_text(self):
        """"<![1 ..." made html.parser raise up to Python 3.13; from 3.14 it reads it as a comment,
        like a browser, and the comment is dropped. Either way no tag in it comes out live -- and
        where the parser rejects it, the whole message comes back as text."""
        from html.parser import HTMLParser

        from agent_system.utils.markdown_render import _sanitize_html

        markup = '<p>a</p><![1 <img src=x onerror=alert(1)>'
        html = _sanitize_html(markup)

        assert "<img" not in html
        try:
            parser = HTMLParser()
            parser.feed(markup)
            parser.close()  # as the sanitiser does: a version may reject it only there
        except Exception:
            assert "<p>" not in html and "&lt;img" in html
        else:
            assert html == "<p>a</p>"

    def test_a_sanitiser_that_fails_shows_the_message_as_text(self, monkeypatch):
        """Whatever makes the parse fail -- a parser that rejects the markup, a bug in a handler --
        the message is shown as text, not half-sanitised."""
        from agent_system.utils import markdown_render

        def breaks(self, tag, attrs):
            raise RuntimeError("a handler bug")

        monkeypatch.setattr(markdown_render._AllowlistSanitizer, "handle_starttag", breaks)

        html = markdown_render._sanitize_html('<p>a <img src=x onerror=alert(1)></p>')

        assert "<" not in html.replace("&lt;", "")
        assert "&lt;img" in html
