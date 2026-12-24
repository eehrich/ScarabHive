"""Slash commands for the chat surfaces: one catalogue, one parser.

Here is what terminal and browser have in common: which commands exist, how a line is read, what a typo probably
meant. Each surface runs a command itself, with what it has.

Skills and plugin commands share the namespace. A built-in wins over a plugin command (``commands:`` in a plugin's
schema.yaml) and that over a skill: a folder dropped in must not shadow shipped code, and neither may take ``/help``.
"""
from __future__ import annotations

import difflib
import re
import shlex
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence

#: Surfaces a command can appear on
CLI = "cli"
WEB = "web"


@dataclass(frozen=True)
class ChatCommand:
    """One built-in command, as every surface should present it."""

    name: str
    aliases: tuple[str, ...]
    summary: str
    usage: str = ""
    surfaces: tuple[str, ...] = (CLI, WEB)

    @property
    def display(self) -> str:
        """What help and the menus show: the usage line, or the name."""
        return self.usage or self.aliases[0]


# The first alias is the name a surface offers. The others are what other coding CLIs call it; no surface shows them,
# they would double the width of the menu. None may be the name of a shipped plugin command: that one could then
# only be typed as plugin:name.
BUILTIN_COMMANDS: tuple[ChatCommand, ...] = (
    ChatCommand("exit", ("/exit", "/quit", "/q", "/bye"),
                "end the chat (Ctrl-D / Ctrl-Z+Enter work too)", surfaces=(CLI,)),
    ChatCommand("new", ("/new", "/clear", "/reset"),
                "start a fresh session (current one stays saved)"),
    # The screen only; /clear is /new, as in other coding CLIs
    ChatCommand("cls", ("/cls",), "clear the screen; the session stays"),
    ChatCommand("session", ("/session",), "show the current session and how to resume it"),
    ChatCommand("sessions", ("/sessions",),
                "list recent sessions of the agents meant for chat (0 = no limit, all = every one)",
                usage="/sessions [count|all]"),
    ChatCommand("resume", ("/resume", "/continue"),
                "continue an earlier session by id or title; bare takes the last one",
                usage="/resume [id|title]"),
    # The title is a session's name, /resume and --session take it (SessionManager.resolve_session_ref): the id
    # cannot change, several stores file their rows under it
    ChatCommand("title", ("/title", "/rename"), "name this session, bare shows the name -- /resume takes it",
                usage="/title [text]"),
    ChatCommand("agent", ("/agent",),
                "agent of this chat: bare lists, a name switches (starts a new session)",
                usage="/agent [name]"),
    # No "/var" alias: that is the head of a path. `usage` stays short, because help pads every row to the longest
    # one; the summary carries the grammar.
    ChatCommand("vars", ("/vars",),
                "session variables: list, KEY=VALUE sets, 'unset KEY', 'clear'",
                usage="/vars [KEY=VALUE ...]"),
    ChatCommand("model", ("/model", "/models", "/llm"),
                "LLM of this session: bare lists, a name switches; 'worker'/'advanced' first: its sub-agents' model",
                usage="/model [profile]"),
    ChatCommand("think", ("/think", "/effort", "/reasoning"),
                "thinking level of this session: bare shows it, 'default' takes the model's own",
                usage="/think [level|default]"),
    ChatCommand("tools", ("/tools",), "tools this agent really has (not what it claims)",
                usage="/tools [filter]"),
    ChatCommand("skills", ("/skills",), "skills you can run, and what this agent loads"),
    ChatCommand("runs", ("/runs", "/ps", "/tasks"), "what the agents are doing now: the runs at work and their step"),
    # Not "/stats": a shipped plugin command has that name
    ChatCommand("costs", ("/costs", "/cost", "/usage"), "session cost so far, including sub-agents"),
    ChatCommand("context", ("/context", "/ctx"),
                "what fills the context window of this session"),
    ChatCommand("history", ("/history", "/hist"), "show the last n exchanges (default 6)",
                usage="/history [n]"),
    ChatCommand("last", ("/last",), "tool calls and results of the last turn, in full"),
    # The text as the model wrote it (chat_actions.last_answer), not as the surface wrapped or rendered it
    ChatCommand("copy", ("/copy",), "copy the last answer to the clipboard"),
    ChatCommand("undo", ("/undo",),
                "drop the last exchange; 'files' also puts back the files it changed",
                usage="/undo [files]"),
    ChatCommand("retry", ("/retry",), "drop the last exchange and ask it again ('files' as /undo)",
                usage="/retry [files]"),
    # Files only, the conversation stays; the checkpoints are the file_checkpoints plugin's
    ChatCommand("rewind", ("/rewind", "/checkpoint", "/restore"),
                "put files back as they were before a checkpoint; bare lists them",
                usage="/rewind [n]"),
    ChatCommand("export", ("/export",), "write this conversation to a markdown file",
                usage="/export [path]"),
    ChatCommand("attach", ("/attach",),
                "attach a file to the NEXT message (repeat for more; "
                "'/attach' lists, '/attach clear' empties; in the browser a "
                "path opens the file picker)",
                usage="/attach [<path> | clear]"),
    ChatCommand("edit", ("/edit", "/editor"),
                "write the next message in $EDITOR -- in the browser, in the input "
                "(argument pre-fills it)",
                usage="/edit [text]"),
    ChatCommand("help", ("/help", "/h", "/?"), "this help; a topic searches the guides", usage="/help [topic]"),
)

#: alias -> canonical name
_COMMAND_ALIASES: dict[str, str] = {
    alias: command.name for command in BUILTIN_COMMANDS for alias in command.aliases
}

# A command word is "/name" without a further slash or dot, which tells a mistyped command ("/hlep") from a path
# ("/etc/nginx/nginx.conf"), an ordinary message.
_NAME = r"[A-Za-z][A-Za-z0-9_-]*"
_COMMAND_WORD = re.compile(r"^/[A-Za-z?][A-Za-z0-9_-]*$")
_COMMAND_NAME = re.compile(rf"^{_NAME}$")

# The qualified plugin spelling, "/context_engineer:compact". Not part of _COMMAND_WORD: such a word is a command only
# where it names a declared one, and "/todo:buy milk" is a message rather than an unknown command.
_QUALIFIED_WORD = re.compile(rf"^/{_NAME}:{_NAME}$")

Kind = Literal["command", "skill", "plugin", "message", "unknown"]


@dataclass(frozen=True)
class Resolution:
    """What a submitted line turned out to be."""

    kind: Kind
    #: Command name, skill name, ``plugin:command``, or None for a plain message.
    name: Optional[str]
    #: Arguments for a command/skill/plugin command, or the message itself.
    payload: str


@dataclass(frozen=True)
class PluginCommand:
    """A slash command a plugin declares in its ``schema.yaml``; it runs one of the plugin's tools (plugin_commands)."""

    plugin: str
    name: str
    summary: str
    #: Flat tool name, already rendered ("context_engineer_compact").
    tool: str
    #: Tool parameter that receives the rest of the line. None = no arguments.
    argument: Optional[str] = None
    argument_hint: str = ""
    #: Parameters the schema fixes for every call ("operation: list"): they pick one behaviour of a tool that has
    #: several. hash=False: a frozen dataclass hashes its fields, and a dict has no hash.
    params: Mapping[str, Any] = field(default_factory=dict, hash=False)

    @property
    def qualified(self) -> str:
        """``plugin:name`` -- the spelling that is never ambiguous."""
        return f"{self.plugin}:{self.name}"


def commands_for(surface: str) -> tuple[ChatCommand, ...]:
    """Built-ins that make sense on *surface*."""
    return tuple(c for c in BUILTIN_COMMANDS if surface in c.surfaces)


def split_first_word(text: str) -> tuple[str, str]:
    """The first word of *text* and the rest. Any blank ends the word: a tab, or the no-break space a browser pastes."""
    parts = text.split(maxsplit=1)
    return (parts[0] if parts else ""), (parts[1].rstrip() if len(parts) > 1 else "")


def parse_chat_command(line: str) -> tuple[Optional[str], str]:
    """Split a prompt line into (command, payload); the command is None for a message, which is then the payload.

    ``("unknown", word)`` is a line that looks like a command and is none, so the caller can say so instead of
    spending a turn on it. ``//`` escapes a message that has to start with a command word.
    """
    stripped = line.strip()
    if not stripped.startswith("/") or "\n" in stripped:
        # Over several lines it is a message, whatever word opens it: a command would drop the rest
        return None, stripped
    if stripped.startswith("//"):
        # An escape only before a command word: "// TODO" and "//192.168.1.1/share" are messages as they stand
        escaped = stripped[1:]
        word, _ = split_first_word(escaped)
        if _COMMAND_WORD.match(word) or _QUALIFIED_WORD.match(word):
            return None, escaped
        return None, stripped
    word, rest = split_first_word(stripped)
    command = _COMMAND_ALIASES.get(word.lower())
    if command is not None:
        return command, rest
    if _COMMAND_WORD.match(word):
        return "unknown", word
    return None, stripped


def is_builtin_command(name: str) -> bool:
    """Whether ``/name`` is taken by a built-in and can never reach anything else."""
    return f"/{name.lower()}" in _COMMAND_ALIASES


def is_typeable_command_name(name: str) -> bool:
    """Whether the parser reads ``/name`` as a command word: not ``compact now``, for one."""
    return bool(_COMMAND_NAME.match(name))


def runnable_skill_names(names: Iterable[str], plugin_commands: Sequence[PluginCommand] = ()) -> list[str]:
    """The skill names a person can invoke as ``/name``.

    A skill's folder may be called what the parser takes for a message (``3d-print``), and one named like a built-in
    or like one of the *plugin_commands* never gets its turn.
    """
    return [name for name in names
            if is_typeable_command_name(name) and not is_builtin_command(name)
            and match_plugin_command(name, plugin_commands) is None]


def match_plugin_command(
    word: str, plugin_commands: Sequence[PluginCommand]
) -> Optional[PluginCommand]:
    """The plugin command a typed word (without the slash) means, or None.

    A bare name counts only while one plugin has it: otherwise the order of registration would decide which one runs.
    """
    lowered = word.lower()
    for command in plugin_commands:
        if command.qualified.lower() == lowered:
            return command
    named = [c for c in plugin_commands if c.name.lower() == lowered]
    return named[0] if len(named) == 1 else None


def resolve(line: str, skill_names: Sequence[str] = (),
            plugin_commands: Sequence[PluginCommand] = ()) -> Resolution:
    """Classify a submitted line; the module docstring says what wins where several have the name."""
    command, payload = parse_chat_command(line)
    word, rest = split_first_word(line)
    if command is None:
        # parse_chat_command does not know the declared commands, so a qualified name comes back as a message
        if _QUALIFIED_WORD.match(word) and "\n" not in line.strip():
            qualified = match_plugin_command(word[1:], plugin_commands)
            if qualified is not None:
                return Resolution("plugin", qualified.qualified, rest)
        return Resolution("message", None, payload)
    if command != "unknown":
        return Resolution("command", command, payload)

    unknown_word = payload[1:]  # payload is the "/word" token for unknowns
    plugin_command = match_plugin_command(unknown_word, plugin_commands)
    if plugin_command is not None:
        return Resolution("plugin", plugin_command.qualified, rest)
    for name in skill_names:
        if name.lower() == unknown_word.lower():
            return Resolution("skill", name, rest)
    return Resolution("unknown", None, payload)


def suggest_command(word: str, extra: Iterable[str] = ()) -> Optional[str]:
    """Closest known command for a typo, or None; *extra* takes names without the slash (skills) that compete too.

    Prefixes first, because difflib scores "/h" far below any cutoff against "/help". Among them a command's own name
    beats an alias of another one: "/res" means /resume, not /new's alias /reset, though that is shorter.
    """
    lowered = word.lower()
    named = {command.aliases[0] for command in BUILTIN_COMMANDS}
    candidates = list(_COMMAND_ALIASES) + [f"/{name}" for name in extra]
    prefixed = sorted((c for c in candidates if c.startswith(lowered)),
                      key=lambda c: (c != lowered, c in _COMMAND_ALIASES and c not in named, len(c)))
    if prefixed:
        return prefixed[0]
    matches = difflib.get_close_matches(lowered, candidates, n=1, cutoff=0.6)
    return matches[0] if matches else None


def needs_escape(text: str) -> bool:
    """Whether a stored message needs its ``//`` back before it is offered in a prompt again.

    "//compact" is stored as "/compact", which would run the command. The exact inverse of the unescape in
    parse_chat_command: with an escape that one does not take off, the agent would get the extra slash.
    """
    stripped = text.strip()
    if not stripped.startswith("/") or stripped.startswith("//"):
        return False
    if "\n" in stripped:
        return False  # multi-line is always a message, never a command
    word, _ = split_first_word(stripped)
    return bool(_COMMAND_WORD.match(word) or _QUALIFIED_WORD.match(word))


@dataclass(frozen=True)
class UndoRequest:
    """What an ``/undo``, ``/retry`` or ``/rewind`` line asks for.

    ``files``: undo the exchange's file changes too. ``overwrite``: put back files changed outside the agent as well.
    ``force``: the browser's word for a session lock that a crashed process left. ``checkpoint``: /rewind only. A word
    may carry a leading ``--``, a number may not.
    """

    files: bool = False
    overwrite: bool = False
    force: bool = False
    checkpoint: Optional[int] = None
    errors: tuple[str, ...] = ()


#: A word with leading dashes (``--files``)
_DASHED_WORD = re.compile(r"^-{1,2}[a-z]+$")
#: A checkpoint number: ASCII digits only ("²".isdigit() is true, int("²") raises).
_DIGITS = re.compile(r"^[0-9]+$")


def parse_undo(payload: str, *, rewind: bool = False) -> UndoRequest:
    """Read the words after /undo, /retry (``rewind=False``) or /rewind."""
    words = {"files": False, "overwrite": False, "force": False}
    checkpoint: Optional[int] = None
    errors: list[str] = []
    allowed = ("overwrite", "force") if rewind else ("files", "overwrite", "force")
    for token in (payload or "").split():
        word = token.lower()
        # Not from a number: "/rewind -1" would go back to the first checkpoint
        if _DASHED_WORD.match(word):
            word = word.lstrip("-")
        if rewind and _DIGITS.match(word) and checkpoint is None:
            checkpoint = int(word)
        elif word in allowed:
            words[word] = True
        else:
            errors.append(token)
    if rewind and checkpoint is None and words["overwrite"]:
        errors.append("overwrite needs a checkpoint number")
    if not rewind and words["overwrite"] and not words["files"]:
        errors.append("overwrite goes with files")
    return UndoRequest(files=words["files"], overwrite=words["overwrite"], force=words["force"],
                       checkpoint=checkpoint, errors=tuple(errors))


# A template variable as Jinja can address it. No hyphens, unlike _NAME: `{{ my-var }}` is a subtraction, and the
# variable would never render.
_VAR_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class VarsRequest:
    """What a ``/vars`` line asks for; one with nothing in it asks for the list."""

    assign: Mapping[str, str]
    unset: tuple[str, ...]
    clear: bool
    errors: tuple[str, ...]

    @property
    def is_query(self) -> bool:
        """Whether the line only asks. One with errors does not: it is refused, not answered with a listing."""
        return not (self.assign or self.unset or self.clear or self.errors)


def split_words(text: str) -> list[str]:
    """Split a command line into words: quotes group, backslashes and ``#`` survive.

    POSIX shlex without its escape character, which would take the backslashes out of a Windows path, and without
    comments, which would cut ``color=#ff0000`` to an empty value. The non-POSIX mode does not group ``greeting="a b"``.
    Raises ValueError on a quote that does not close.
    """
    lexer = shlex.shlex(text, posix=True)
    lexer.whitespace_split = True
    lexer.escape = ""
    lexer.commenters = ""
    return list(lexer)


def parse_vars(payload: str) -> VarsRequest:
    """Read the rest of a ``/vars`` line.

    ``KEY=VALUE`` words as ``--vars`` takes them; ``KEY=`` sets an empty string. ``clear`` and ``unset`` are reserved
    as the first word. Never raises: a malformed line comes back as ``errors`` for the surface to print.
    """
    text = payload.strip()
    if not text:
        return VarsRequest({}, (), False, ())
    try:
        tokens = split_words(text)
    except ValueError as exc:
        return VarsRequest({}, (), False, (f"could not read the line: {exc}",))
    if not tokens:
        return VarsRequest({}, (), False, ())

    head = tokens[0].lower()
    if head == "clear":
        extra = " ".join(tokens[1:])
        errors = (f"/vars clear takes no arguments (got {extra})",) if extra else ()
        return VarsRequest({}, (), not errors, errors)
    if head == "unset":
        names: list[str] = []
        errors_list: list[str] = []
        for token in tokens[1:]:
            if _VAR_NAME.match(token):
                names.append(token)
            else:
                errors_list.append(f"not a variable name: {token}")
        if not names and not errors_list:
            errors_list.append("/vars unset needs at least one name")
        return VarsRequest({}, tuple(names), False, tuple(errors_list))

    assign: dict[str, str] = {}
    errors_list = []
    for token in tokens:
        key, sep, value = token.partition("=")
        if not sep:
            errors_list.append(f"expected KEY=VALUE, got: {token}")
            continue
        name = key.strip()
        if not _VAR_NAME.match(name):
            errors_list.append(
                f"not a usable variable name: {name or '(empty)'} "
                f"-- letters, digits and _ only, not starting with a digit")
            continue
        assign[name] = value
    return VarsRequest(assign, (), False, tuple(errors_list))


def refuse_fixed(request: VarsRequest, fixed: Optional[Mapping[str, Any]]) -> VarsRequest:
    """*request*, refused where it sets one of the agent's ``fixed_vars``.

    The prompt renders those over the session's variables, so the value would seem set and change nothing. Unsetting
    one stays allowed: a session from before the name was fixed may still hold it.
    """
    fixed = fixed or {}
    names = [name for name in request.assign if name in fixed]
    if not names:
        return request
    return replace(request, errors=request.errors + tuple(
        f"{name} is fixed by this agent's configuration ({name}={fixed[name]}); a session cannot change it"
        for name in names))


def apply_vars(current: Mapping[str, Any], request: VarsRequest) -> dict[str, Any]:
    """The variables a session holds after *request*, as a new dict; unchanged for a request with errors.

    Never in place: for a session it does not know, the tracker hands out a throwaway ``{}``.
    """
    if request.errors:
        return dict(current)
    if request.clear:
        return {}
    result = dict(current)
    for name in request.unset:
        result.pop(name, None)
    result.update(request.assign)
    return result


async def store_vars(tracker: Any, session_manager: Any, user_id: str,
                     session_id: str, new_vars: Mapping[str, Any]) -> bool:
    """Write *new_vars* as the session's complete variable set; returns whether it reached the disk too.

    Both halves replace what is there, or a removed variable would come back: the tracker is cleared first, because
    ``set_session_template_vars`` only adds, and the stored ``context_vars`` are replaced, not merged.

    Raises what a failed write raises, so the surface can say that the change did not stick.
    """
    tracker.clear_session_template_vars(session_id)
    if new_vars:
        tracker.set_session_template_vars(session_id, dict(new_vars))
    if session_manager is None or not user_id:
        return False
    return bool(await session_manager.replace_session_context_vars(
        user_id, session_id, dict(new_vars)))


#: The group of a tool whose name no registered server claims
UNKNOWN_SERVER = "(unknown server)"


def group_tools_by_server(
    tools: Sequence[dict], server_names: Iterable[str]
) -> list[tuple[str, list[dict]]]:
    """The tools of ``/tools`` under the server that provides them, sorted by server name.

    A tool's name starts with its server's, and the longest server name that fits counts: ``coder_file_ops_read_file``
    belongs to ``coder_file_ops``, not to ``coder``. A server with one tool may give it its own name (``todo``).
    """
    known = sorted(server_names, key=len, reverse=True)
    groups: dict[str, list[dict]] = {}
    for tool in tools:
        name = tool.get("name", "?")
        server = next(
            (s for s in known if name == s or name.startswith(s + "_")),
            UNKNOWN_SERVER,
        )
        groups.setdefault(server, []).append(tool)
    return [(server, groups[server]) for server in sorted(groups)]
