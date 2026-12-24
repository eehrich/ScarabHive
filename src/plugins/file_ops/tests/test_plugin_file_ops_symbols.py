"""What the semantic index stores, and what it must never store.

The measured reason these tests exist (18.09.2026): the embedding model reads
256 tokens and drops the rest without a word. Every assertion here is about
that boundary -- a document that is too long is not an error anywhere, it is
just a file half of which cannot be found.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from plugins.file_ops import symbols

PY = '''\
"""Module about tea."""
import os


def brew(leaves, water):
    """Pour water over leaves."""
    return leaves + water


class Pot:
    """A vessel."""

    def pour(self, cup):
        """Fill the cup."""
        return cup

    class Lid:
        """Nested on purpose."""

        def close(self):
            return True
'''


def labels(docs):
    return [d.label for d in docs]


def test_a_python_file_is_split_into_its_symbols():
    docs = symbols.documents(Path("tea.py"), PY)
    assert labels(docs) == [
        "module",
        "def brew(leaves, water)",
        "class Pot()",
        "def Pot.pour(self, cup)",
        "class Pot.Lid()",
        "def Pot.Lid.close(self)",
    ]


def test_every_symbol_knows_the_line_it_starts_on():
    """A hit that cannot say where it is costs a full file read."""
    lines = {d.label: d.line for d in symbols.documents(Path("tea.py"), PY)}
    body = PY.splitlines()
    assert body[lines["def brew(leaves, water)"] - 1].startswith("def brew")
    assert body[lines["def Pot.pour(self, cup)"] - 1].strip().startswith("def pour")


def test_the_document_carries_path_signature_and_docstring():
    """All three are what the query is compared against: a question names the
    module, the function or the words of its description."""
    doc = next(d for d in symbols.documents(Path("a/tea.py"), PY)
               if d.label.startswith("def brew"))
    assert "a/tea.py" in doc.text or "a\\tea.py" in doc.text
    assert "def brew(leaves, water)" in doc.text
    assert "Pour water over leaves." in doc.text


def test_a_body_is_cut_to_what_the_model_reads():
    """A docstring of 40k characters would be embedded up to its first 256
    tokens either way -- but it would also be stored, queried and shipped."""
    long_doc = 'def f():\n    """' + ("word " * 20000) + '"""\n    return 1\n'
    doc = symbols.documents(Path("long.py"), long_doc)[0]
    assert len(doc.text) <= symbols.MAX_BODY_CHARS + 200


def test_a_file_that_does_not_parse_still_lands_in_the_index():
    """Python 2, a template, a fragment: unparsable is not uninteresting."""
    docs = symbols.documents(Path("broken.py"), "def f(:\n  print 'hi'\n")
    assert docs and docs[0].label.startswith("lines ")


def test_markdown_is_split_at_its_headings():
    text = "# Title\nintro\n\n## Setup\nrun it\n\n## Usage\ncall it\n"
    docs = symbols.documents(Path("r.md"), text)
    assert labels(docs) == ["Title", "Setup", "Usage"]
    assert "run it" in docs[1].text
    assert docs[1].line == 4


def test_anything_else_becomes_overlapping_windows():
    """YAML, JSON, JS: no parser, but the content still has to be findable,
    and the overlap is what keeps a hit from being cut in half."""
    text = "\n".join(f"key_{i}: value" for i in range(50))
    docs = symbols.documents(Path("c.yaml"), text)
    assert len(docs) > 1
    assert docs[0].line == 1 and docs[1].line == symbols.WINDOW_STEP + 1
    assert "key_17: value" in docs[0].text and "key_17: value" in docs[1].text


def test_one_data_file_cannot_fill_the_whole_index():
    """Measured on the coder tree: one Blender mesh made 400 documents and the
    JSON fixtures 3.521 -- embedding time spent on noise that then competes
    with real code for the top ten."""
    text = "\n".join(f"line {i}" for i in range(50_000))
    assert len(symbols.documents(Path("huge.yaml"), text)) == \
        symbols.MAX_WINDOWS_PER_FILE


def test_a_file_that_is_not_code_or_prose_is_one_document():
    """A mesh, a lockfile, a dump: findable by its path, unable to flood."""
    mesh = "\n".join(f"v {i}.0 {i}.5 {i}.2" for i in range(5000))
    docs = symbols.documents(Path("ball.obj"), mesh)
    assert len(docs) == 1 and docs[0].label == "file"


def test_a_large_source_file_keeps_all_of_its_symbols():
    """The old ceiling of 400 cut the tail off large test files silently --
    and 400 test functions is a normal size in this repository."""
    text = "\n\n".join(f'def test_{i}():\n    """Check {i}."""\n    return {i}'
                       for i in range(600))
    docs = symbols.documents(Path("test_big.py"), text)
    assert len(docs) == 600


def test_an_empty_file_is_no_document():
    assert symbols.documents(Path("e.py"), "   \n\n") == []


def test_a_heading_with_no_body_is_still_one_document_and_no_more():
    """An empty vector matches everything a little and nothing well, so blank
    stretches must not become documents of their own.

    (This replaces an assertion that every document has non-empty text -- it
    could not fail, because a document always carries its path and label.)
    """
    docs = symbols.documents(Path("b.md"), "# One\n\n\n\n## Two\n\n\n")
    assert labels(docs) == ["One", "Two"]


# --- what a parser, a heading and a window take for what -------------------------------------------------------------

def test_a_file_the_parser_gives_up_on_is_indexed_in_windows():
    """MemoryError ("Parser stack overflowed"), not SyntaxError: one such file ended the index for good."""
    chain = "def dispatch(op):\n    if op == 0:\n        return 0\n" + "".join(
        f"    elif op == {i}:\n        return {i}\n" for i in range(1, 6000))
    docs = symbols.documents(Path("dispatch.py"), chain)
    assert docs[0].label.startswith("lines ") and "def dispatch" in docs[0].text


def test_definitions_under_a_condition_or_a_try_are_indexed():
    text = (
        "import sys\n"
        "try:\n    import tomllib\nexcept ImportError:\n    def load_toml(path):\n        return None\n"
        "if sys.platform == 'win32':\n    class Clipboard:\n"
        "        with open('x'):\n            def paste(self):\n                pass\n"
        "else:\n    def clipboard(name):\n        def helper():\n            pass\n")
    docs = symbols.documents(Path("nested.py"), text)
    assert [(d.line, d.label) for d in docs] == [
        (5, "def load_toml(path)"), (8, "class Clipboard()"), (10, "def Clipboard.paste(self)"),
        (13, "def clipboard(name)")]


def test_a_definition_at_the_end_of_a_long_elif_chain_is_reached():
    """Every branch nests one level deeper."""
    chain = "if x == 0:\n    pass\n" + "".join(f"elif x == {i}:\n    pass\n" for i in range(1, 1500))
    docs = symbols.documents(Path("chain.py"), chain + "else:\n    def last():\n        pass\n")
    assert labels(docs) == ["def last()"]


def test_a_comment_in_a_code_block_is_no_heading():
    text = ("# Install\n```bash\n# first the tools\nmake\n~~~\n# still code\n````\n"
            "text\n~~~\n# also code\n```\n# and this\n~~~~\n## Use\n"
            "- a list\n    ```sh\n# not indented, still code\n    ```\n#hashtag\n")
    docs = symbols.documents(Path("r.md"), text)
    assert [(d.line, d.label) for d in docs] == [(1, "Install"), (14, "Use")]
    assert "# first the tools" in docs[0].text


def test_an_underlined_title_is_the_heading_not_its_underline():
    docs = symbols.documents(Path("r.rst"), "Overview\n========\nfirst\n\nDetails\n-------\nsecond\n")
    assert [(d.line, d.label) for d in docs] == [(1, "Overview"), (5, "Details")]
    docs = symbols.documents(Path("r.md"), "Overview\n===\nfirst\n\nno title\n---\nsecond\n")
    assert [(d.line, d.label) for d in docs] == [(1, "Overview")]


def test_a_long_section_is_indexed_to_its_end():
    body = "\n".join(f"sentence number {i} about the kettle" for i in range(100))
    docs = symbols.documents(Path("r.md"), f"intro\n\n## Kettles\n{body}\n## End\nx\n")
    kettles = [d for d in docs if d.label == "Kettles"]
    assert len(kettles) > 3 and kettles[0].line == 3
    assert any("sentence number 99 " in d.text for d in kettles)
    lines = f"intro\n\n## Kettles\n{body}".split("\n")
    assert all(lines[d.line - 1].lstrip("# ") in d.text for d in kettles), "a hit names a line its text does not start at"
    assert all(len(d.text) <= symbols.MAX_BODY_CHARS + 50 for d in kettles)


def test_a_file_with_headings_and_its_windows_are_capped_like_any_text():
    body = "\n".join(f"sentence number {i} about the kettle" for i in range(6000))
    docs = symbols.documents(Path("book.md"), f"# One\n{body}\n# Last\nx\n")
    assert [docs[0].label, docs[-1].label] == ["One", "Last"], "a heading was dropped"
    assert len(docs) == symbols.MAX_WINDOWS_PER_FILE + 2


def test_text_of_an_unknown_suffix_is_indexed_to_its_end():
    text = "\n".join(f"step {i}: heat the water" for i in range(200))
    docs = symbols.documents(Path("notes.adoc"), text)
    assert len(docs) > 5 and "step 199:" in docs[-1].text


def test_long_lines_are_cut_into_pieces_not_off():
    """A paragraph per line, as prose is often written: twenty of them are far more than one document holds."""
    text = "\n".join(f"paragraph {i} " + "word " * 200 + f"end{i}" for i in range(6))
    docs = symbols.documents(Path("book.txt"), text)
    assert all(any(f"end{i}" in d.text for d in docs) for i in range(6))
    minified = symbols.documents(Path("app.js"), "x=1;" * 100_000)
    assert len(minified) <= symbols.MAX_LINE_CHARS // symbols.MAX_BODY_CHARS + 1, "machine-made: its head is enough"


def test_a_form_feed_is_no_line_end():
    """grep_search and read_file count lines by the newline alone."""
    text = "\n".join(["one\x0cstill one", "x\u2028y", "a\x1cb"] + [f"line {i}" for i in range(4, 60)])
    docs = symbols.documents(Path("ff.txt"), text)
    lines = text.split("\n")
    assert all(d.text.split("\n")[2] == lines[d.line - 1] for d in docs)


def test_half_a_character_in_a_docstring_reaches_no_store():
    [doc] = symbols.documents(Path("esc.py"), 'def f():\n    "caf\\udce9"\n')
    doc.text.encode("utf-8")


def test_a_bad_escape_in_an_indexed_file_is_not_printed(tmp_path):
    """Python prints a SyntaxWarning to stderr for each: lines about somebody's file in the terminal of the agent."""
    code = ("from pathlib import Path\nfrom plugins.file_ops import symbols\n"
            "assert symbols.documents(Path('a.py'), 'import re\\nx = \"\\\\d+\"\\ndef f(): pass\\n')\n")
    source = Path(symbols.__file__).parents[2]
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                          env={**os.environ, "PYTHONPATH": str(source), "AGENT_DATA_DIR": str(tmp_path)})
    assert done.returncode == 0, done.stderr
    assert "SyntaxWarning" not in done.stderr
