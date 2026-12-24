"""What the semantic index stores: one document per symbol, not per file.

Measured on this repository (18.09.2026, all-MiniLM-L6-v2, the model behind
:mod:`agent_system.utils.vector_store`):

* the model reads **256 tokens** and drops the rest silently,
* a whole source file as one document therefore embeds the module head — which
  is why a search for a function used to answer with READMEs,
* a 50-line window is no better: 95 % of them are longer than 256 tokens, a
  30-line window still 81 %. Code is token-dense,
* a symbol — its signature plus the first lines of its docstring — has a median
  of 59 tokens (p90 241). What the index holds is what the model actually read.

So the unit here is a symbol: a function, a class, a heading section, and for
everything else a short window. Each document carries its path, because the
path is part of what a question is about ("the sub agent manager's cancel"),
and each knows its line, so a hit points at code instead of at a file.

The path is the one relative to the indexed directory. An absolute path puts
the same prefix -- home directory, checkout location, a temp dir -- in front of
every document: it tells them apart by nothing, dilutes each of them, and made
the ranking depend on where the tree lies (measured 28.09.2026: "end a login
session" ranked a method first under a Windows or Linux temp path and its
class first under the macOS one; relative, the method, on every machine).
"""

from __future__ import annotations

import ast
import re
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Tuple

#: A generic window, for text that has neither symbols nor headings: so many
#: lines or MAX_BODY_CHARS, whichever comes first. Sized to stay under the
#: model's 256 tokens. WINDOW_STEP is where the next one starts after a full one.
WINDOW_LINES = 20
WINDOW_STEP = 16

#: A line longer than this is machine-made (minified code, embedded data): its
#: head is indexed, not all of it.
MAX_LINE_CHARS = 5000

#: How much of a docstring or a section body goes into the vector. Beyond this
#: the model reads nothing anyway.
MAX_BODY_CHARS = 700

#: Symbols are real structure, so the ceiling only guards against the absurd.
#: It used to be 400 for everything, which silently dropped the tail of large
#: test files -- 400 is a normal number of test functions in this repository.
MAX_SYMBOLS_PER_FILE = 2000

#: Windows are guesses, and a generated file makes thousands of them: noise that
#: costs embedding time and competes with real code for the top ten.
MAX_WINDOWS_PER_FILE = 150

#: What the documents look like. A store built from another format is rebuilt,
#: not mixed with new documents (index_pass.py, the index state).
#: 2: the path in a document is relative to the indexed directory.
#: 3: windows for every text that is no data, for the rest of a long section too;
#: definitions under if/try/with; a file decoded as read_file decodes it.
DOCUMENT_FORMAT = 3

PYTHON_SUFFIXES = {".py", ".pyi"}
HEADING_SUFFIXES = {".md", ".markdown", ".rst"}

#: Text that is data -- records, meshes, lockfiles, logs -- is worth exactly one
#: document: findable by its path, unable to flood the index. Measured on one
#: tree: a single .obj mesh made 400 windows, 62 JSON files 3.521. Everything
#: else is cut into windows, whatever its suffix.
DATA_SUFFIXES = {
    ".json", ".jsonl", ".ndjson", ".geojson", ".ipynb", ".csv", ".tsv",
    ".lock", ".sum", ".log", ".map", ".svg",
    ".obj", ".mtl", ".ply", ".stl", ".off", ".gltf", ".dae", ".vtk", ".pdb",
}

#: The name indexed source is parsed under. Its bad escapes are its author's business, not lines in this terminal.
_PARSED_AS = "<indexed file>"
warnings.filterwarnings("ignore", category=SyntaxWarning, module=_PARSED_AS)

#: A paragraph above a "===" is its title to Markdown, however long it is.
_TITLE_CHARS = 200
_ATX_HEADING = re.compile(r"#{1,6}(?:\s|$)")
_FENCE = re.compile(r"\s*(`{3,}|~{3,})(.*)$")
#: The line under a title: "===" in Markdown, any of its adornments in reStructuredText.
_UNDERLINE = re.compile(r"={2,}\s*$")
_RST_UNDERLINE = re.compile(r"([=\-~^\"'+*#])\1{2,}\s*$")


@dataclass(frozen=True)
class SymbolDoc:
    """One unit of the semantic index."""

    line: int
    #: What a result list shows: "def Class.method(a, b)", "## Heading", "lines 40-60"
    label: str
    #: What is embedded.
    text: str


def documents(path: Path, text: str) -> List[SymbolDoc]:
    """Split *text* into the documents the index stores for *path*."""
    if not text.strip():
        return []
    suffix = path.suffix.lower()
    if suffix in PYTHON_SUFFIXES:
        docs = _python(path, text)
        # A file that does not parse (a template, Python 2, a fragment) still
        # has content worth finding, so it falls through to windows rather
        # than out of the index.
        if docs:
            return docs[:MAX_SYMBOLS_PER_FILE]
    elif suffix in HEADING_SUFFIXES:
        docs = _headings(path, text)
        if docs:
            return docs[:MAX_SYMBOLS_PER_FILE]
    if suffix in DATA_SUFFIXES:
        return [_doc(path, 1, "file", text)]
    return list(_windows(path, enumerate(_lines(text), 1), WINDOW_LINES))[:MAX_WINDOWS_PER_FILE]


def _doc(path: Path, line: int, label: str, body: str) -> SymbolDoc:
    body = body.strip()[:MAX_BODY_CHARS]
    text = f"{path}\n{label}\n{body}" if body else f"{path}\n{label}"
    # A docstring may spell half a character ("\ud800"), which no store takes.
    return SymbolDoc(line=line, label=label, text=text.encode("utf-8", "replace").decode("utf-8"))


def _lines(text: str) -> List[str]:
    """The lines as read_file numbers them: they end at "\\n" alone, a form feed is a character of its line."""
    return [line.rstrip("\r") for line in text.removesuffix("\n").split("\n")]


def _definitions(tree: ast.Module) -> Iterator[Tuple[ast.stmt, str]]:
    """(function or class, the prefix of its name) in the order of the file, those under an if, a try or a with
    included. Nested helpers inside a function are implementation detail; indexing them buries the function they
    belong to. A stack, not recursion: every branch of an elif chain nests one level deeper."""
    stack: List[Tuple[ast.AST, str]] = [(tree, "")]
    while stack:
        node, prefix = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node, prefix
            continue
        if isinstance(node, ast.ClassDef):
            yield node, prefix
            prefix = f"{prefix}{node.name}."
        inner = [child for child in ast.iter_child_nodes(node)
                 if isinstance(child, (ast.stmt, ast.excepthandler, ast.match_case))]
        stack.extend((child, prefix) for child in reversed(inner))


def _python(path: Path, text: str) -> List[SymbolDoc]:
    """Module docstring plus every function and class, methods included."""
    try:
        tree = ast.parse(text, _PARSED_AS)
    except (SyntaxError, ValueError, RecursionError, MemoryError):   # MemoryError: "Parser stack overflowed"
        return []

    docs: List[SymbolDoc] = []
    module_doc = ast.get_docstring(tree)
    if module_doc:
        docs.append(_doc(path, 1, "module", module_doc))
    for node, prefix in _definitions(tree):
        if isinstance(node, ast.ClassDef):
            bases = ", ".join(b.id for b in node.bases if isinstance(b, ast.Name))
            label = f"class {prefix}{node.name}({bases})"
        else:
            args = ", ".join(a.arg for a in node.args.args)
            label = f"def {prefix}{node.name}({args})"
        docs.append(_doc(path, node.lineno, label, ast.get_docstring(node) or ""))
    return docs


def _headings(path: Path, text: str) -> List[SymbolDoc]:
    """One document per heading section, the heading itself as the label; what of a section is longer than one
    document follows in windows under the same heading, MAX_WINDOWS_PER_FILE of them in the file. Empty for a file
    without a heading."""
    rst = path.suffix.lower() == ".rst"
    underline = _RST_UNDERLINE if rst else _UNDERLINE
    lines = _lines(text)
    titles: List[Tuple[int, str, int]] = []       # index of the heading, its text, index of the first line below it
    fence = ""
    for index, line in enumerate(lines):
        mark = None if rst else _FENCE.match(line)
        if mark and not fence:
            fence = mark[1] if mark[1][0] == "~" or "`" not in mark[2] else ""    # else inline code: ```x```
        elif mark and mark[1].startswith(fence) and not mark[2].strip():
            fence = ""
        elif fence:
            continue                              # code: its "# comment" is no heading
        elif not rst and _ATX_HEADING.match(line):
            titles.append((index, line.strip("# ").strip() or "section", index + 1))
        elif (index and underline.match(line) and lines[index - 1].strip()
              and not (titles and titles[-1][2] == index)):
            titles.append((index - 1, lines[index - 1].strip(), index + 1))
    if not titles:
        return []

    docs = list(_windows(path, enumerate(lines[:titles[0][0]], 1), None, "intro"))[:MAX_WINDOWS_PER_FILE]
    left = MAX_WINDOWS_PER_FILE - len(docs)
    for (index, title, below), following in zip(titles, [*titles[1:], (len(lines), "", 0)]):
        title = title[:_TITLE_CHARS]
        section = list(_windows(path, enumerate(lines[below:following[0]], below + 1), None, title))
        docs.append(replace(section[0], line=index + 1) if section else _doc(path, index + 1, title, ""))
        docs.extend(section[1:1 + left])
        left -= len(section[1:1 + left])
    return docs


def _windows(path: Path, lines: Iterable[Tuple[int, str]], most_lines: Optional[int],
             label: str = "") -> Iterator[SymbolDoc]:
    """Overlapping windows over numbered lines, each at most *most_lines* and as long as one document may be;
    without a *label* each is named by its lines."""
    pieces = [(number, line[at:at + MAX_BODY_CHARS]) for number, line in lines
              for at in range(0, max(1, min(len(line), MAX_LINE_CHARS)), MAX_BODY_CHARS)]
    start = 0
    while start < len(pieces):
        end, size = start, 0
        while end < len(pieces) and (most_lines is None or end - start < most_lines):
            size += len(pieces[end][1]) + 1
            if size > MAX_BODY_CHARS + 1 and end > start:
                break
            end += 1
        chunk = pieces[start:end]
        body = "\n".join(piece for _, piece in chunk)
        if body.strip():
            yield _doc(path, chunk[0][0], label or f"lines {chunk[0][0]}-{chunk[-1][0]}", body)
        if end == len(pieces):
            return
        # The overlap of a full window; less of a short one, or long lines would be indexed several times over.
        start = end - (WINDOW_LINES - WINDOW_STEP) * min(end - start, WINDOW_LINES) // WINDOW_LINES
