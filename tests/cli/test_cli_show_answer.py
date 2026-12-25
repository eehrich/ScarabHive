"""An agent's answer on stdout (cli_utils.common.show_answer), as --color asks.

agent-cli, agent-run and the terminal chat print every answer through it: its Markdown drawn with colours
where they show, HTML for --color html, the text as the model wrote it otherwise -- into a pipe, a file,
under NO_COLOR or TERM=dumb. JSON always as it is. Rich draws for real here; only the mode is set.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from agent_system.cli_utils import common

ANSWER = "# Found it\n\nLine one\nline two\n\n- **bold** item"


def _plain(out: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", out)


def _shown(monkeypatch, capsys, mode: str, text: str, terminal: bool = False, term: str = "xterm-256color") -> str:
    monkeypatch.setattr(common, "color_mode", mode)
    monkeypatch.setattr(common, "ansi_capable_stdout", lambda: terminal)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", term)
    common.show_answer(text)
    return capsys.readouterr().out


@pytest.mark.parametrize("mode, terminal, term", [("auto", False, "xterm"), ("never", True, "xterm"),
                                                  ("text", True, "xterm"), ("auto", True, "dumb")])
def test_the_text_as_the_model_wrote_it_where_nothing_is_drawn(monkeypatch, capsys, mode, terminal, term):
    assert _shown(monkeypatch, capsys, mode, ANSWER, terminal, term) == ANSWER + "\n"


#: Clears the screen, writes the clipboard (OSC 52), rings, and reorders the line.
ACTS = "one\x1b[2Jtwo \x1b]52;c;cm0=\x07three \x9b1Gfour \u202efive"


@pytest.mark.parametrize("mode", ["auto", "never"])
def test_an_answer_does_nothing_to_the_terminal_that_shows_it(monkeypatch, capsys, mode):
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    shown = _plain(_shown(monkeypatch, capsys, mode, ACTS, terminal=True))   # without the drawing's own colours
    assert shown.split() == ["one[2Jtwo", "]52;c;cm0=three", "1Gfour", "five"], ascii(shown)


def test_an_answer_goes_into_a_pipe_as_the_model_wrote_it(monkeypatch, capsys):
    assert _shown(monkeypatch, capsys, "auto", ACTS) == ACTS + "\n"


def test_status_error_and_one_shot_sanitize_terminal_escapes(monkeypatch, capsys):
    from types import SimpleNamespace
    from agent_system.cli_utils.commands import one_shot

    monkeypatch.setattr(common, "color_mode", "never")
    status_line = common.format_status_event(SimpleNamespace(phase="progress", server="srv\x1b[2J", message=ACTS))
    assert "\x1b" not in status_line and "\x9b" not in status_line and "\u202e" not in status_line
    err_line = common.format_error(ACTS)
    assert "\x1b" not in err_line and "\x9b" not in err_line and "\u202e" not in err_line

    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    one_shot.print_result(
        {"calls": [{"server": "s\x1b[2J", "action": "a", "result": {"k": ACTS}}], "errors": [ACTS]},
        raw=False, show_tools=True, verbose=False, streamed_errors=[],
    )
    out = _plain(capsys.readouterr().out)
    assert "\x1b" not in out and "\x9b" not in out and "\u202e" not in out


def test_a_ctrl_c_as_the_run_finishes_leaves_the_loop_fit_for_the_next(monkeypatch):
    """The finished run's stop() is still queued then; left there, it ends the loop's next run at once."""
    import asyncio
    from agent_system.cli_utils.commands import one_shot

    loop = asyncio.new_event_loop()
    pressed = []

    def ctrl_c():
        pressed.append(True)
        raise KeyboardInterrupt

    async def collect():
        loop.call_soon(ctrl_c)   # runs after this returned, before what the finished task queues
        return {"summary": "ok"}

    async def after():
        await asyncio.sleep(0)
        return "ran"

    monkeypatch.setattr(one_shot, "get_cli_loop", lambda: loop)
    try:
        control = one_shot.RunControl("req-1")
        assert control.run(collect(), "hi") == {"summary": "ok"}
        assert pressed and control.stopped, "fixture: no Ctrl-C reached the run"
        assert loop.run_until_complete(after()) == "ran"
    finally:
        loop.close()


@pytest.mark.parametrize("mode, terminal", [("auto", True), ("ansi", False), ("always", False)])
def test_markdown_is_drawn_on_a_terminal_and_a_line_break_stays_one(monkeypatch, capsys, mode, terminal):
    out = _shown(monkeypatch, capsys, mode, ANSWER, terminal)
    assert "\x1b[" in out, "no colours: " + out   # --color asked for them, into a pipe too
    out = _plain(out)
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    assert "Found it" in out and "#" not in out and "**" not in out, out   # drawn, not the marks
    assert lines.index("line two") == lines.index("Line one") + 1, "the line break was joined: " + out


def test_html_in_an_answer_stays_text_on_a_terminal(monkeypatch, capsys):
    """As in the chat: Rich on its own drops it, and with it a placeholder like <name>."""
    out = _plain(_shown(monkeypatch, capsys, "ansi", "Run agent-cli --agent <name> now.\n\n<div>block</div>"))
    assert "--agent <name> now." in out and "<div>block</div>" in out, out


def test_a_line_break_tag_in_a_table_cell_breaks_the_line(monkeypatch, capsys):
    out = _plain(_shown(monkeypatch, capsys, "ansi", "| day | open |\n|---|---|\n| Mo<br>Sa | yes |"))
    lines = [line.strip("│ ") for line in out.splitlines()]
    assert "<br>" not in out and any(line.startswith("Mo") for line in lines) \
        and any(line.startswith("Sa") for line in lines), out


def test_a_line_break_tag_on_a_line_of_its_own_is_one_too(monkeypatch, capsys):
    """Markdown would make it a block of HTML, drawn as code; the chat has no HTML blocks. One that ends a
    paragraph draws no line, in the chat neither."""
    def gap(text: str) -> int:
        lines = [line.strip() for line in _plain(_shown(monkeypatch, capsys, "ansi", text)).splitlines()]
        return lines.index("Line two") - lines.index("Line one")

    plain = gap("Line one\n\nLine two")
    assert gap("Line one\n\n<br>\n\nLine two") == plain + 2  # a paragraph of one empty line between
    assert gap("Line one<br>\n\nLine two") == plain and gap("**Line one<br>**\n\nLine two") == plain
    out = _plain(_shown(monkeypatch, capsys, "ansi", "- a\n- <br>\n- c\n\n## Heading\n<br>\nSome **bold** text"))
    assert out.count("•") == 3 and "Some bold text" in out and "<br>" not in out, out


@pytest.mark.parametrize("silenced", [{"NO_COLOR": "1", "TERM": "xterm-256color"}, {"NO_COLOR": "1", "TERM": "dumb"}],
                         ids=["NO_COLOR", "NO_COLOR+TERM=dumb"])
def test_colours_asked_for_reach_a_real_pipe_under_no_color_or_a_dumb_term(silenced):
    """--color always into a pipe: a real one, with a file descriptor (pytest's capture has none, and Rich
    takes another path without) -- on Windows Rich would use the console API, which a pipe ignores. NO_COLOR
    and TERM=dumb only silence the automatic choice; a dumb terminal gets a link as text, not as an OSC 8
    escape, an image's too (no image, as in the chat), an autolink once -- if its text is its address. Links
    are the chat's: another scheme stays text. The child imports the agent_system this test imported, not
    whatever the venv points at."""
    script = ("from agent_system.cli_utils import common\n"
              "common.color_mode = 'always'\n"
              "common.show_answer('**bold** and `code` [docs](https://example.com/docs)"
              " ![chart](https://example.com/c.png) <https://example.com/auto> <https://example.com/a%20b>"
              " [ftp](ftp://example.com/f) <ftp://example.com/g>')\n")
    src = str(Path(common.__file__).resolve().parents[2])
    env = {**{k: v for k, v in os.environ.items() if k != "NO_COLOR"}, **silenced,
           "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")]))}
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, env=env, timeout=60)
    assert out.returncode == 0, out.stderr
    # a foreground colour, not just bold: NO_COLOR alone leaves "\x1b[1m" for `code`, colour gives "\x1b[1;36;40m"
    assert re.search(rb"\x1b\[(?:\d+;)*(?:3[0-8]|9[0-7])(?:;\d+)*m", out.stdout), out.stdout
    dumb = silenced["TERM"] == "dumb"
    assert (b"\x1b]8;" in out.stdout) != dumb and b"https://example.com/docs" in out.stdout \
        and b"https://example.com/c.png" in out.stdout, out.stdout
    assert not dumb or (out.stdout.count(b"https://example.com/auto") == 1
                        and out.stdout.count(b"https://example.com/a%20b") == 1), out.stdout
    # ftp: markdown-it's own check lets it pass, the chat's does not
    assert b"[ftp](ftp://example.com/f) <ftp://example.com/g>" in out.stdout, out.stdout


def test_a_fence_around_the_whole_answer_is_the_answer(monkeypatch, capsys):
    out = _shown(monkeypatch, capsys, "ansi", "```markdown\n" + ANSWER + "\n```")
    assert "Found it" in out and "#" not in out and "```" not in out, out


@pytest.mark.parametrize("mode", ["ansi", "html", "text"])
def test_json_is_printed_as_it_is(monkeypatch, capsys, mode):
    answer = json.dumps({"city": "Oslo", "days": 3}, indent=2)
    assert _shown(monkeypatch, capsys, mode, answer) == answer + "\n"


def test_html_is_the_servers_rendering(monkeypatch, capsys):
    out = _shown(monkeypatch, capsys, "html", ANSWER + "\n\n<script>x()</script>")
    assert "<h1>Found it</h1>" in out and "<strong>bold</strong>" in out, out
    assert "<script>" not in out, out


def test_a_drawing_that_fails_still_prints_the_answer(monkeypatch, capsys):
    def broken(_text, **_kwargs):
        raise RuntimeError("no terminal after all")

    monkeypatch.setattr(common, "render_with_rich", broken)
    assert _shown(monkeypatch, capsys, "ansi", ANSWER) == ANSWER + "\n"


@pytest.mark.parametrize("term", ["xterm-256color", "dumb"])
def test_a_file_an_agent_handed_over_links_to_the_file_itself(monkeypatch, capsys, tmp_path, term):
    """The chat shows it as the picture from the server; the terminal runs beside the file and opens it."""
    from agent_system.services import session_files
    monkeypatch.setattr(session_files, "default_root", lambda: tmp_path)
    picture = tmp_path / "alice" / "s-1" / "forest bg.png"
    picture.parent.mkdir(parents=True)
    picture.write_bytes(b"png")

    out = _shown(monkeypatch, capsys, "ansi", "Done: ![forest bg](/api/sessions/s-1/files/forest%20bg.png) and"
                 " [gone](/api/sessions/s-1/files/gone.png)", True, term)

    flat = re.sub(r"\s+", "", _plain(out))  # a dumb terminal prints the address, wrapped at its width
    assert picture.resolve().as_uri() in flat, out
    assert "/api/sessions/s-1/files/gone.png" in flat and flat.count("file://") == 1, \
        "a link to no file stays the address: " + out
