"""Tests for the modernized agent-cli UI/UX: prompt keybindings, live status toolbar,
grouped/wrapped /help, left-aligned Rich markdown, adaptive tables, and coloured listings."""
from __future__ import annotations

import asyncio
import io
import os
import re
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from prompt_toolkit.output import ColorDepth
from prompt_toolkit.styles import default_ui_style, merge_styles

from agent_system import run_tree
from agent_system.chat_commands import CLI, PluginCommand, commands_for
from agent_system.cli_utils import cli_parser, common, session_listing, users as users_cli
from agent_system.cli_utils.chat import agent_setup, display, prompt_input, repl
from agent_system.cli_utils.chat.context import _ChatContext
from agent_system.cli_utils.chat.prompt_input import _build_prompt_editor
from agent_system.cli_utils.commands import runs as runs_cmd
from agent_system.cli_utils.commands.table import print_table
from agent_system.utils.text import display_width
from test_cli_chat import pt_prompt  # noqa: F401 - real prompt_toolkit over a pipe

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    return ANSI.sub("", text)


def _ctx(**overrides) -> _ChatContext:
    defaults = dict(
        agent=SimpleNamespace(llm=SimpleNamespace(model="model-x")),
        entry_name="coder",
        session_service=None,
        session_user="cli_user",
        session_id="a1b2c3d4e5",
        was_new_session=True,
        llm_profile="smart",
        llm_override=None,
        llm_profile_info=None,
        show_status=True,
    )
    defaults.update(overrides)
    return _ChatContext(**defaults)


class TestPromptErgonomics:
    def test_alt_enter_inserts_newline_while_enter_submits(self, pt_prompt):  # noqa: F811
        editor = _build_prompt_editor([])
        assert editor is not None
        # ESC + CR is Alt+Enter; trailing LF submits.
        pt_prompt.send_text("line one\x1b\rline two\n")
        assert editor.read("> ") == "line one\nline two"

    def test_right_arrow_accepts_reply_suggestion_on_empty_line_only(self, pt_prompt):  # noqa: F811
        editor = _build_prompt_editor([])
        assert editor is not None
        editor.suggestion = "yes, proceed"
        # ESC [ C is Right arrow; trailing LF submits.
        pt_prompt.send_text("\x1b[C\n")
        assert editor.read("> ") == "yes, proceed"

        editor.suggestion = "yes, proceed"
        pt_prompt.send_text("no\x1b[C\n")
        assert editor.read("> ") == "no"

    def test_right_arrow_during_ctrl_r_search_does_not_inject_suggestion(self, pt_prompt, monkeypatch):  # noqa: F811
        monkeypatch.setenv("TERM", "xterm-256color")
        editor = _build_prompt_editor(["older command"])
        assert editor is not None
        editor.suggestion = "SHOULD_NOT_APPEAR"
        seen_search: list[str] = []
        editor._session.search_buffer.on_text_changed += lambda buf: seen_search.append(buf.text)
        # Ctrl-R enters search buffer, type "old", Left, Right, Enter twice to accept.
        pt_prompt.send_text("\x12old\x1b[D\x1b[C\r\r")
        returned = editor.read("> ")
        assert "old" in seen_search, f"Ctrl-R never typed into search buffer: {seen_search!r}"
        assert all("SHOULD_NOT_APPEAR" not in s for s in seen_search), seen_search
        assert "SHOULD_NOT_APPEAR" not in returned

    def test_configure_ui_persists_across_reseed_and_respects_no_color(self, pt_prompt):  # noqa: F811
        editor = _build_prompt_editor([])
        assert editor is not None
        toolbar = lambda: [("class:bottom-toolbar.agent", " coder")]
        editor.configure_ui(ansi=True, bottom_toolbar=toolbar, cont_prompt="… ")
        assert editor._session.style is not None
        assert editor._session.bottom_toolbar is toolbar
        assert editor._session.reserve_space_for_menu == 6
        assert editor._session.color_depth is None

        # Continuation gutter appears on explicit newlines (wrap_count=0), not soft wraps (wrap_count>0).
        cont = editor._session.prompt_continuation
        assert cont(2, 1, 0) == [("class:prompt.cont", "… ")]
        assert cont(2, 0, 1) == [("class:prompt.cont", "  ")]

        editor.reseed(["prior"])
        assert editor._session.style is not None
        assert editor._session.bottom_toolbar is toolbar

        editor.configure_ui(ansi=False, bottom_toolbar=toolbar, cont_prompt="... ")
        assert editor._session.style is None
        assert editor._session.bottom_toolbar is None
        assert editor._session.color_depth == ColorDepth.DEPTH_1_BIT
        assert editor._continuation.color_depth == ColorDepth.DEPTH_1_BIT
        # Placeholder under ansi=False must be an unstyled plain string.
        editor.suggestion = "yes"
        pt_prompt.send_text("x\n")
        editor.read("> ")
        assert editor._session.placeholder == "yes   (Tab)"

    def test_completion_current_style_overrides_default_rgb_boxes(self):
        merged = merge_styles([default_ui_style(), prompt_input._prompt_style()])
        for cls in ("class:completion-menu.completion.current", "class:completion-menu.meta.completion.current"):
            attrs = merged.get_attrs_for_style_str(cls)
            assert attrs.color == "default" and attrs.bgcolor == "default", (cls, attrs)
            assert attrs.reverse is True
        assert merged.get_attrs_for_style_str("class:prompt.cont").bold is False
        assert merged.get_attrs_for_style_str("class:bottom-toolbar").reverse is False
        cont_attrs = merged.get_attrs_for_style_str("class:prompt.cont")
        assert cont_attrs.bold is False


class TestStatusToolbar:
    def test_toolbar_keeps_attachments_and_never_leaves_dangling_separator(self, monkeypatch):
        ctx = _ctx(
            llm_profile="very-long-profile-name-that-would-crowd-narrow-bars",
            llm_params={"thinking_level": "high"},
            attachments=["one.png", "two.png"],
            session_title="Very long session title that fills narrow rows",
        )
        ctx.last_context = (172000, 200000)  # 86% -> err class
        ctx.total_usage = {"cost": 0.1234}
        renderer = display.ChatRenderer(ansi=True, out=io.StringIO(), width_override=80)

        for cols in (120, 80, 52):
            monkeypatch.setattr(repl.shutil, "get_terminal_size",
                                lambda fallback=None, c=cols: os.terminal_size((c, 24)))
            parts = repl._status_toolbar(ctx, renderer, SimpleNamespace(suggestion=None, typed_text=lambda: ""))
            text = "".join(t for _, t in parts)
            assert display_width(text) <= cols - 1, (cols, text)
            assert not text.rstrip().endswith("·"), f"dangling separator at {cols}: {text!r}"
            assert "2 attached" in text, f"attachments dropped at {cols}: {text!r}"
            assert "ctx 86%" in text
            classes = {cls for cls, _ in parts}
            assert "class:bottom-toolbar.err" in classes

    def test_toolbar_keeps_display_title_after_save_clears_pending_title(self, monkeypatch):
        ctx = _ctx(session_title="Sprint review")
        ctx.session_title = None  # cleared by _save_now() once persisted
        renderer = display.ChatRenderer(ansi=True, out=io.StringIO(), width_override=120)
        monkeypatch.setattr(repl.shutil, "get_terminal_size",
                            lambda fallback=None: os.terminal_size((120, 24)))
        text = "".join(t for _, t in repl._status_toolbar(ctx, renderer, None))
        assert "Sprint review" in text

    def test_toolbar_truncates_long_agent_name_and_guards_exceptions(self, monkeypatch):
        ctx = _ctx(entry_name="very_long_agent_name_" * 4, llm_profile=None)
        renderer = display.ChatRenderer(ansi=True, out=io.StringIO(), width_override=30)
        monkeypatch.setattr(repl.shutil, "get_terminal_size",
                            lambda fallback=None: os.terminal_size((30, 24)))
        parts = repl._status_toolbar(ctx, renderer, None)
        text = "".join(t for _, t in parts)
        assert display_width(text) <= 29

        # Corrupt context must not raise out of bottom_toolbar callback.
        assert repl._status_toolbar(SimpleNamespace(), renderer, None) == []

    def test_toolbar_accept_hint_only_shown_when_buffer_is_empty(self, monkeypatch):
        ctx = _ctx()
        renderer = display.ChatRenderer(ansi=True, out=io.StringIO(), width_override=120)
        monkeypatch.setattr(repl.shutil, "get_terminal_size",
                            lambda fallback=None: os.terminal_size((120, 24)))
        empty_ed = SimpleNamespace(suggestion="yes", typed_text=lambda: "")
        typing_ed = SimpleNamespace(suggestion="yes", typed_text=lambda: "no")
        assert "Tab/→ accept" in "".join(t for _, t in repl._status_toolbar(ctx, renderer, empty_ed))
        assert "Tab/→ accept" not in "".join(t for _, t in repl._status_toolbar(ctx, renderer, typing_ed))


class TestGroupedHelpAndBanner:
    @pytest.mark.parametrize("width", [80, 46, 20])
    def test_help_lists_every_command_styles_plugins_and_wraps_within_width(self, width):
        plugins = [PluginCommand(
            plugin="ctx", name="compact",
            summary="Shrink older conversation turns into a dense summary when context fills up \x1b]0;owned\x07 日本語日本語日本語日本語",
            tool="ctx_compact", argument="focus", argument_hint="[focus]\x1b[31m",
        )]
        rendered = repl._help_text(["teach"], plugins, ansi=True, width=width)
        assert "\x1b[" in rendered
        assert "\x1b]0;" not in rendered and "\x07" not in rendered
        plain = _plain(rendered)
        for cmd in commands_for(CLI):
            assert cmd.aliases[0] in plain or width < display_width(cmd.aliases[0]) + 4, f"missing {cmd.aliases[0]}"
        assert "Alt+Enter" in plain
        assert "Session" in plain and "Agent & Model" in plain and "Conversation" in plain
        if width >= 46:
            assert "/compact [focus]" in plain
            assert "\x1b[36m/compact [focus]" in rendered
        assert max(display_width(line) for line in plain.splitlines()) <= width

    def test_plain_help_emits_no_escapes(self):
        plain = repl._help_text(["teach"], ansi=False, width=80)
        assert "\x1b" not in plain

    def test_banner_keeps_contiguous_agent_phrase_and_shows_tiers(self, capsys):
        ctx = _ctx(llm_tiers={"worker": {"profile": "fast"}}, session_title="Audit")
        renderer = display.ChatRenderer(ansi=True, out=io.StringIO(), width_override=90)
        repl._print_banner(ctx, renderer)
        out = capsys.readouterr().out
        assert "\x1b[" in out
        assert "Chat with coder" in out
        assert "worker=fast" in _plain(out)
        assert "Audit" in _plain(out)


class TestRichMarkdownAndTables:
    def test_markdown_left_aligns_h1_and_omits_black_inline_code_box(self, monkeypatch, capsys):
        monkeypatch.setattr(common, "color_mode", "always")
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("TERM", "xterm-256color")
        common.show_answer("# Heading\n\nUse `agent-cli chat`.\n")
        raw = capsys.readouterr().out
        assert "\x1b[" in raw
        assert ";40m" not in raw and "[40m" not in raw, f"black background rectangle found: {raw!r}"
        first_line = _plain(raw).splitlines()[0]
        assert first_line.startswith("Heading"), f"H1 was not left-aligned: {first_line!r}"

    def test_print_table_uses_rich_with_color_and_github_without(self, monkeypatch, capsys):
        headers = ["NAME", "ENABLED"]

        monkeypatch.setattr(common, "color_mode", "never")
        print_table([["alpha", common.colorize("YES", "32")]], headers)
        plain_out = capsys.readouterr().out
        assert "\x1b" not in plain_out
        assert "| NAME" in plain_out

        monkeypatch.setattr(common, "color_mode", "always")
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("TERM", "xterm-256color")
        print_table([["alpha", common.colorize("YES", "32")]], headers)
        rich_out = capsys.readouterr().out
        assert "\x1b[32mYES\x1b[0m" in rich_out
        assert "NAME" in _plain(rich_out) and "alpha" in _plain(rich_out)
        assert "| NAME" not in _plain(rich_out)


class TestColoredRunTreeAndListings:
    def test_colored_run_tree_preserves_width_even_at_deep_nesting(self):
        now = datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc)
        assert run_tree.render([], now=now, width=60, color=True) == ["Nothing at work."]

        # Build a 16-level deep chain so indent+mark exceeds room at width=40.
        deep = []
        for idx in range(16):
            deep.append({
                "run_id": f"r{idx}",
                "parent_session": f"r{idx - 1}" if idx else "",
                "agent": "coder",
                "title": f"Step {idx}",
                "state": "working",
                "started": "2026-11-18T11:50:00Z",
                "step_label": "",
            })
        for plain_flag in (False, True):
            plain_lines = run_tree.render(deep, now=now, width=40, plain=plain_flag, color=False)
            colored_lines = run_tree.render(deep, now=now, width=40, plain=plain_flag, color=True)
            assert [_plain(line) for line in colored_lines] == plain_lines
            assert max(display_width(_plain(line)) for line in colored_lines) <= 40

    def test_runs_watch_footer_honours_no_color_and_dumb_term(self, monkeypatch, capsys):
        monkeypatch.setenv("TERM", "xterm-256color")
        monkeypatch.setattr(common, "color_mode", "never")
        monkeypatch.setattr(runs_cmd, "ansi_capable_stdout", lambda: True)
        monkeypatch.setattr(runs_cmd, "runs_text", lambda out=None: "Nothing at work.")
        monkeypatch.setattr(runs_cmd.time, "sleep", lambda _s: (_ for _ in ()).throw(KeyboardInterrupt))
        runs_cmd.run_runs_command(SimpleNamespace(watch=True), None)
        out = capsys.readouterr().out
        assert "\x1b[90m" not in out
        assert "watching" in out

        # TERM=dumb must not emit ANSI clear escapes.
        monkeypatch.setenv("TERM", "dumb")
        runs_cmd.run_runs_command(SimpleNamespace(watch=True), None)
        dumb_out = capsys.readouterr().out
        assert "\x1b[H\x1b[2J" not in dumb_out and ("-" * 40) in dumb_out

    def test_failed_run_needing_attention_stays_red(self):
        now = datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc)
        lines = run_tree.render([{
            "run_id": "r1", "parent_session": "", "agent": "coder", "title": "Build",
            "state": "failed", "needs_you": True, "ended": "2026-11-18T11:55:00Z", "reason": "boom",
        }], now=now, width=60, color=True)
        assert any("\x1b[31m" in line and "boom" in line for line in lines), lines

    def test_colored_session_line_matches_plain_visible_content_even_when_title_cut_to_empty(self):
        # At width=85, the 46-char ephemeral ID leaves 0 cols for title; padding must stay outside ANSI resets
        # so trailing spaces are stripped (82 cols, not 99).
        for sid, width in (("a1b2c3d4e5", 90), ("ephemeral-71bc299c-c707-4b83-aa71-4c91440cee00", 85)):
            entry = {
                "session_id": sid,
                "updated_at": "2026-09-10T12:16:17+00:00",
                "message_count": 7,
                "agent_name": "coder",
                "title": "Modernize CLI",
            }
            plain = session_listing.format_session_line(entry, current_session_id=sid, width=width, color=False)
            colored = session_listing.format_session_line(entry, current_session_id=sid, width=width, color=True)
            assert "\x1b[" in colored
            assert _plain(colored) == plain
            assert display_width(_plain(colored)) <= width

    def test_users_echo_preserves_ansi_under_color_always_into_non_tty(self, monkeypatch, capsys):
        monkeypatch.setattr(common, "color_mode", "always")
        users_cli._echo(common.colorize("User Information: alice", "1;36"))
        assert "\x1b[1;36mUser Information: alice\x1b[0m" in capsys.readouterr().out

    def test_supports_color_handles_duck_typed_stream_without_isatty(self, monkeypatch):
        monkeypatch.setattr(common, "color_mode", "auto")
        monkeypatch.setattr(common, "ansi_capable_stdout", lambda: True)
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.delenv("FORCE_COLOR", raising=False)
        monkeypatch.setenv("TERM", "xterm-256color")
        assert common.supports_color(SimpleNamespace(encoding="cp437")) is False


class TestContextBarAndHelpParser:
    def test_context_shows_fill_bar_rounded_severity_and_clean_cached_spacing(self, monkeypatch):
        class _Agent:
            agent_config = SimpleNamespace(default_llm_profile="p", llm_params=None)
            llm = SimpleNamespace(model="m", context_window=200000)

            def __init__(self):
                self._session_tracker = SimpleNamespace(
                    get_session_messages=lambda sid: [SimpleNamespace(role="user", content="hello")]
                )

            async def describe_context_inputs(self, session_id=None):
                return "system", [{"name": "t1"}]

        # 64.6% displays "(65%)" and must match yellow ("33") severity, with no comma glued to the bar.
        bar, color = agent_setup._context_bar(129200, 200000, unicode_ok=True)
        assert color == "33" and len(bar) == 16
        assert agent_setup._context_bar(20000, 200000, unicode_ok=False) == ("[##..............]", "32")
        assert agent_setup._context_bar(250000, 200000, unicode_ok=False) == ("[################]", "31")

        monkeypatch.setattr(
            agent_setup, "measured_context",
            lambda _agent, _sid: {"prompt_tokens": 129200, "window": 200000, "cached": 90000, "is_stale": False},
        )
        ctx = _ctx(agent=_Agent())
        out = io.StringIO()
        renderer = display.ChatRenderer(ansi=True, out=out, width_override=160)
        asyncio.run(agent_setup._show_context(ctx, renderer))
        raw = out.getvalue()
        text = _plain(raw)
        assert "1 message" in text and "1 messages" not in text
        assert "1 tool" in text and "1 tools" not in text
        assert "90,000 of them cached" in text
        assert "\x1b[33m" in raw
        assert "░," not in text and "█," not in text
        assert "░" in text or "█" in text

    def test_cli_parser_groups_options_and_includes_examples(self):
        parser, _ = cli_parser.main_parser()
        top_help = parser.format_help()
        assert "usage: agent-cli" in top_help
        assert "Examples:" in top_help

        chat_parser = parser._subparsers._group_actions[0].choices["chat"]
        chat_help = chat_parser.format_help()
        for heading in ("Attachments:", "Agent & model:", "Session:", "Session archive:", "Examples:"):
            assert heading in chat_help, f"missing group {heading}"
