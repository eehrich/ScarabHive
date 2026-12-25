"""Markdown to HTML on the server: one renderer for the debate-forum panel, the help viewer and ``agent-cli --color html``.

The dialect is the chat's (static/js/chat/render.js: markdown-it), with one difference: raw HTML in the text is read as
HTML and then cut down to an allowlist, where the chat shows it as text. Fenced code gets ``class="language-<lang>"``,
which Prism.js colours in the browser.
"""
from __future__ import annotations

import logging
import re
from functools import lru_cache
from html import escape as html_escape
from html.parser import HTMLParser
from itertools import groupby
from typing import Any, Callable

logger = logging.getLogger(__name__)

# A whole answer in a ```markdown or ```md fence, as models sometimes write it.
_MD_WRAPPER_RE = re.compile(r"^```(?:markdown|md)\s*\n(.*?)\n```\s*$", re.DOTALL)


def extract_markdown_content(text: str) -> str:
    """Unwrap a response fully enclosed in a ```markdown``` / ```md fence.

    Returns the inner content, or the original text when there is no wrapper.
    """
    m = _MD_WRAPPER_RE.match(text.strip())
    return m.group(1) if m else text


#: A longer text is shown as it is: in the parser some inputs cost the square of their length.
MAX_CHARS = 512 * 1024
#: How many tokens one text may have looked at in search of the "]" that ends a link's text. Every "[" searches anew, up
#: to a hundred deep; a document needs one token in ten characters at most.
_MAX_LABEL_TOKENS = 200_000

#: Markup without attributes, and what ends it.
_BARE_MARKUP = re.compile(r"<!--|<\?|<!\[CDATA\[|<!(?=[A-Za-z])")
_MARKUP_END = {"<!--": "-->", "<?": "?>", "<![CDATA[": "]]>", "<!": ">"}


def _html_rule(html_tag: Callable[[Any, bool], bool]) -> Callable[[Any, bool], bool]:
    """markdown-it's rule for HTML in a line, but its pattern searches the rest of the text at every ``<!--`` that
    nothing ends. Here such an opener is text, and one without an end speaks for all behind it."""
    def rule(state: Any, silent: bool) -> bool:
        opener = _BARE_MARKUP.match(state.src, state.pos)
        if opener is None:
            return html_tag(state, silent)
        ending = _MARKUP_END[opener[0]]
        if state.pos >= state.cache.get(ending, len(state.src)):
            return False
        # "<!-->" is a whole comment
        found = state.src.find(ending, state.pos + 2 if ending == "-->" else opener.end())
        if found < 0:
            state.cache[ending] = state.pos  # beside the parser's own entries, whose keys are numbers
            return False
        end = found + len(ending)
        if not silent:
            state.push("html_inline", "", 0).content = state.src[state.pos:end]
        state.pos = end
        return True

    return rule


def _skip_within_limit(skip_token: Callable[[Any], None]) -> Callable[[Any], None]:
    def skip(state: Any) -> None:
        looked_at = state.env["label tokens"] = state.env.get("label tokens", 0) + 1
        if looked_at > _MAX_LABEL_TOKENS:
            state.pos = state.posMax  # no "]" found: the "[" is text, as with one nested too deep
        else:
            skip_token(state)

    return skip


def _joined_texts(state: Any) -> None:
    """markdown-it's ``fragments_join``, which copies the text joined so far for every piece it adds."""
    level = 0
    tokens = []
    for is_text, run in groupby(state.tokens, key=lambda token: token.type == "text"):
        pieces = list(run)
        if is_text:
            pieces[-1].content = "".join(piece.content for piece in pieces)
            pieces = pieces[-1:]
        for token in pieces:
            level -= token.nesting < 0
            token.level = level
            level += token.nesting > 0
        tokens += pieces
    state.tokens[:] = tokens


@lru_cache(maxsize=None)
def _converter(line_breaks: bool):
    """The parser for one way to read a single newline. Callers share it over threads: a render keeps its state to
    itself, and the rules are collected here, before a second thread can meet them half collected."""
    from markdown_it import MarkdownIt
    from markdown_it.rules_inline import html_inline

    # html_block off: a block that begins with a tag would be HTML to its end, and the Markdown in it text.
    converter = MarkdownIt("js-default", {"html": True, "breaks": line_breaks}).disable("html_block")
    converter.inline.ruler.at("html_inline", _html_rule(html_inline))
    converter.inline.ruler2.at("fragments_join", _joined_texts)
    converter.inline.skipToken = _skip_within_limit(converter.inline.skipToken)
    converter.validateLink = lambda url: True  # _safe_url decides
    converter.normalizeLink = lambda url: url  # as written: the help viewer looks for a file of that name
    converter.render("a")
    return converter


#: What Markdown produces. Raw HTML in a model's answer can be whatever a tool fetched, so everything else is removed, not
#: only what looks dangerous. No <img>: the reader's browser would send a request to an address the text chose, which is
#: how an injected prompt gets data out.
DEFAULT_ALLOWED_TAGS = frozenset({
    "h1", "h2", "h3", "h4", "h5", "h6", "p", "br", "hr", "strong", "em",
    "code", "pre", "ul", "ol", "li", "table", "thead", "tbody", "tr", "th",
    "td", "a", "blockquote", "s",
})

#: Attributes kept per tag; every other attribute goes.
_ALLOWED_ATTRS = {"a": {"href", "title"}, "code": {"class"},
                  "img": {"src", "alt", "title"}, "ol": {"start"}}
_URL_ATTRS = {"href", "src"}
_SAFE_SCHEMES = {"http", "https", "mailto"}
_SCHEME = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.\-]*):")
_CODE_CLASS = re.compile(r"^language-[\w+#.\-]+$")

#: HTML's element names. One that is not allowed is removed; anything else in angle brackets is a placeholder the model
#: wrote ("<id>") and is shown as text, where a browser would swallow it as an unknown element.
_HTML_ELEMENTS = frozenset("""
    a abbr address area article aside audio b base bdi bdo blockquote body br
    button canvas caption cite code col colgroup data datalist dd del details dfn
    dialog div dl dt em embed fieldset figcaption figure font footer form frame
    frameset h1 h2 h3 h4 h5 h6 head header hgroup hr html i iframe img input ins
    kbd label legend li link main map mark marquee math menu meta meter nav
    noembed noframes noscript object ol optgroup option output p param picture
    plaintext pre progress q rp rt ruby s samp script search section select slot
    small source span strike strong style sub summary sup svg table tbody td
    template textarea tfoot th thead time title tr track tt u ul var video wbr xmp
""".split())

#: Removed together with their content, which is code. Any other tag that is not allowed goes alone and its text stays: a
#: model that writes "the <svg> element" unfenced must not lose the rest of its answer.
_DROP_CONTENT = frozenset({"script", "style"})


def _safe_url(value: str) -> bool:
    # Browsers ignore control characters and white space inside a scheme ("java\tscript:").
    squeezed = re.sub(r"[\x00-\x20\x7f]", "", value)
    scheme = _SCHEME.match(squeezed)
    return scheme is None or scheme.group(1).lower() in _SAFE_SCHEMES


class _AllowlistSanitizer(HTMLParser):
    """Rebuilds the document from parsed tokens: only allowed tags with allowed, re-quoted attributes are written, all
    text is escaped. Nothing of the input reaches the output verbatim, so markup the browser would read differently from
    this parser cannot survive as markup. Takes the whole document in one ``feed``."""

    def __init__(self, allowed_tags: frozenset[str]) -> None:
        super().__init__(convert_charrefs=True)
        self.allowed_tags = allowed_tags
        self.out: list[str] = []
        #: Inside a <script> or <style> that is closed further on.
        self.dropping = False
        #: Of _DROP_CONTENT, the tags without an end tag from here on.
        self.never_closed: set[str] = set()
        self.tag_at = 0
        #: The allowed tags written and not closed yet. Each is closed where its parent closes, or at the end: a
        #: "<strong>" named in prose would take over everything the page shows behind this text.
        self.open: list[str] = []

    def parse_starttag(self, i):
        self.tag_at = i
        return super().parse_starttag(i)

    def set_cdata_mode(self, elem, **kwargs):
        # The parser reads everything behind a <title>, <textarea>, <iframe>, <script> ... as text up to the end tag. A
        # tag named in prose has none, and the rest of the document would be shown as its source.
        if self.dropping:
            super().set_cdata_mode(elem, **kwargs)

    def _is_closed(self, tag: str) -> bool:
        if tag not in self.never_closed:
            if re.compile(rf"</{tag}\s*>", re.IGNORECASE).search(self.rawdata, self.tag_at):
                return True
            self.never_closed.add(tag)
        return False

    def handle_starttag(self, tag, attrs):
        if tag in _DROP_CONTENT:
            self.dropping = self._is_closed(tag)
            return
        if tag not in self.allowed_tags:
            if tag not in _HTML_ELEMENTS:
                self.out.append(html_escape(self.get_starttag_text() or "", quote=False))
            return
        # A line break between the rows of a raw HTML table: a browser would move it above the table as an empty line.
        if tag == "br" and "table" in self.open and not {"td", "th"} & set(self.open):
            return
        kept = []
        for name, value in attrs:
            if value is None or name not in _ALLOWED_ATTRS.get(tag, ()):
                continue
            if name in _URL_ATTRS and not _safe_url(value):
                continue
            if tag == "code" and name == "class" and not _CODE_CLASS.match(value):
                continue
            if name == "start" and not value.isdigit():
                continue
            kept.append(f' {name}="{html_escape(value, quote=True)}"')
        self.out.append(f"<{tag}{''.join(kept)}>")
        if tag not in _VOID_TAGS:
            self.open.append(tag)

    def handle_startendtag(self, tag, attrs):
        # HTML ignores the slash: <strong/> is open. The parser does not read on as text behind <script/>.
        if tag not in _DROP_CONTENT:
            self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if tag in _DROP_CONTENT:
            self.dropping = False
        elif tag in self.allowed_tags:
            if tag in self.open:  # an end tag nothing opened is dropped
                while (inner := self.open.pop()) != tag:
                    self.out.append(f"</{inner}>")
                self.out.append(f"</{tag}>")
        elif tag not in _HTML_ELEMENTS:
            self.out.append(html_escape(f"</{tag}>", quote=False))

    def handle_data(self, data):
        if not self.dropping:
            self.out.append(_escape_text(data, in_code="code" in self.open))

    # No tags of HTML's: <?php ... ?>, <!DOCTYPE html> and <![CDATA[...]]> are what the text is about.
    def handle_pi(self, data):
        self.handle_data(f"<?{data}>")

    def handle_decl(self, decl):
        self.handle_data(f"<!{decl}>")

    def unknown_decl(self, data):
        self.handle_data(f"<![{data}]]>")

    def close(self):
        super().close()
        self.out.extend(f"</{tag}>" for tag in reversed(self.open))
        self.open = []


_VOID_TAGS = frozenset({"br", "hr", "img"})


def _escape_text(text: str, in_code: bool = False) -> str:
    # A quote needs no escaping in text; in code it is written as &quot; all the same: readers of the HTML take both.
    escaped = html_escape(text, quote=False)
    return escaped.replace('"', "&quot;") if in_code else escaped


def _sanitize_html(html: str, allowed_tags: frozenset[str] = DEFAULT_ALLOWED_TAGS) -> str:
    """Keep only allowed tags and attributes; escape everything else as text.

    A limit: the parser decodes attributes, so a raw ``<a href="?a=1&copy=2">`` loses its ``&copy`` to ``©``. A Markdown
    link does not, its ``&`` arrives escaped.
    """
    parser = _AllowlistSanitizer(allowed_tags)
    try:
        parser.feed(html)
        parser.close()
    except Exception as exc:  # html.parser raises AssertionError on "<![1" up to Python 3.13
        logger.warning("HTML sanitiser failed (%s: %s); showing the message as text",
                       type(exc).__name__, exc)
        return _escape_text(html)
    return "".join(parser.out)


_BLOCK_TAGS = r"(?:table|thead|tbody|tr|td|th|pre|ul|ol|li|blockquote|div|h[1-6])"
_WRAPPED_BLOCK = re.compile(rf"<p>(\s*<({_BLOCK_TAGS})\b.*?</\2>\s*)</p>", re.DOTALL)


def _unwrap_raw_blocks(html: str) -> str:
    """A raw HTML block the model wrote (a <table>) arrives wrapped in <p>; a browser would close the <p> in front of
    the table and leave an empty paragraph behind it."""
    return _WRAPPED_BLOCK.sub(r"\1", html)


def markdown_to_html(
    text: str,
    *,
    allowed_tags: frozenset[str] | set[str] = DEFAULT_ALLOWED_TAGS,
    line_breaks: bool = True,
) -> str | None:
    """Convert Markdown ``text`` to sanitised HTML; None for an empty text or something that is no string.

    ``line_breaks=False`` reads text as a document rather than an agent's answer: a single newline is a space, as
    Markdown has it. A text of more than ``MAX_CHARS`` comes back as it is, in a ``<pre>``.
    """
    if not text or not isinstance(text, str):
        return None
    if len(text) > MAX_CHARS:
        return f"<pre>{_escape_text(text)}</pre>"
    html = _converter(line_breaks).render(extract_markdown_content(text)).rstrip("\n")
    return _sanitize_html(_unwrap_raw_blocks(html), frozenset(allowed_tags))
