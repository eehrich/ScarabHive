from __future__ import annotations

from typing import Dict, Any, Tuple
import logging
from functools import lru_cache
from pathlib import Path
from jinja2 import FileSystemLoader
from jinja2.exceptions import SecurityError
from jinja2.sandbox import SandboxedEnvironment
from datetime import datetime, timedelta
import pytz


logger = logging.getLogger(__name__)

#: Most characters, items or bits a ``*`` or ``**`` in a prompt may build.
_MAX_BINOP_SIZE = 100_000


class PromptSandbox(SandboxedEnvironment):
    """Jinja's sandbox, plus a size limit on ``*`` and ``**``.

    The sandbox keeps a template away from Python internals, not from cost: ``{{ 9 ** 99999999 }}`` is folded
    at compile time in one C call that holds the GIL and freezes the whole process, and ``'a' * 10**9`` fills
    the memory. Intercepted operators are not constant-folded, so both go through :meth:`call_binop`.
    Not bounded: memory a template builds through string methods and filters (``|center``, ``.ljust``) or by
    doubling a string in a loop. Only a process limit bounds that; prompts that are not trusted with resources
    belong in a separate process, not in this renderer.
    """

    intercepted_binops = frozenset({"*", "**"})

    def call_binop(self, context, operator, left, right):
        if _binop_size(operator, left, right) > _MAX_BINOP_SIZE:
            raise SecurityError(f"'{operator}' in a prompt would build more than {_MAX_BINOP_SIZE} characters, "
                                "items or bits")
        return super().call_binop(context, operator, left, right)


def _binop_size(operator: str, left: Any, right: Any) -> int:
    """Size of what ``left <operator> right`` would build: length for a repeated sequence, bits for an int."""
    if operator == "*":
        if isinstance(left, int) and isinstance(right, (str, list, tuple)):
            left, right = right, left
        if isinstance(left, (str, list, tuple)) and isinstance(right, int):
            return len(left) * right
        if isinstance(left, int) and isinstance(right, int):
            return left.bit_length() + right.bit_length()
    elif isinstance(left, int) and isinstance(right, int) and right > 0:
        return left.bit_length() * right
    return 0


#: For prompt text without a file (an agent's inline ``system_prompt``): no loader, so no ``{% include %}``. Sandboxed,
#: because a prompt is text somebody writes: without it ``{{ cycler.__init__.__globals__.os }}`` runs code in this process.
PROMPT_ENV = PromptSandbox(autoescape=False)


@lru_cache(maxsize=256)
def compiled(env: PromptSandbox, source: str) -> Any:
    """``env.from_string(source)``, compiled once per environment and text.

    A prompt renders on every model call, and compiling takes far longer than rendering. An edit still takes effect at once:
    the text is read from disk each time, and other text is another key. An ``{% include %}`` is resolved when the template
    renders, by the loader, which reloads an edited partial. Templates may render in several threads at once.
    """
    return env.from_string(source)

#: Partials any prompt may include, so that a shared rule lives in one file.
SHARED_PROMPT_DIR = Path("config/prompts")

def strip_prompt_comments(source: str, origin: str = "prompt") -> str:
    """The template source without its ``<!-- ... -->`` comments.

    Such a comment is a note for whoever edits the prompt. One that fills its line takes the line with it. Applied to the
    source before Jinja renders it: text that comes in through a variable keeps whatever it contains.

    ``str.find`` instead of a regex, which rescans to the end from every unclosed opener: quadratic, on every model call.
    """
    out = []
    pos = 0
    while (start := source.find("<!--", pos)) != -1:
        end = source.find("-->", start + 4)
        if end == -1:
            logger.warning("Unclosed '<!--' in %s at offset %d: everything after "
                           "it is sent to the model", origin, start)
            break
        end += 3
        # Never beyond the text not yet handled: a line full of comments would be searched again for each of them.
        newline = source.rfind("\n", pos, start)
        line_start = newline + 1 if newline != -1 else pos
        at_line_start = newline != -1 or pos == 0 or source[pos - 1] == "\n"
        line_end = end
        while line_end < len(source) and source[line_end] in " \t\r":
            line_end += 1
        if (at_line_start and not source[line_start:start].strip(" \t")
                and (line_end == len(source) or source[line_end] == "\n")):
            out.append(source[pos:line_start])
            pos = line_end + 1
        else:
            out.append(source[pos:start])
            pos = end
    out.append(source[pos:])
    return "".join(out)


class _CommentStrippingLoader(FileSystemLoader):
    """FileSystemLoader whose templates arrive without HTML comments, so an
    ``{% include %}`` partial is stripped like the prompt that includes it."""

    def get_source(self, environment, template):
        source, filename, uptodate = super().get_source(environment, template)
        return strip_prompt_comments(source, filename), filename, uptodate


def get_datetime_context(timezone_str: str = "UTC", location: str = "Unknown") -> Dict[str, Any]:
    """Generate current datetime context for prompt templates."""
    now = datetime.now(pytz.timezone(timezone_str))
    tomorrow = now + timedelta(days=1)
    return {
        "current_date": now.strftime("%Y-%m-%d"),
        "current_time": now.strftime("%H:%M:%S"),
        "current_datetime": now.isoformat(),
        "current_timezone": timezone_str,
        "current_location": location,
        "tomorrow_date": tomorrow.strftime("%Y-%m-%d"),
        "current_weekday": now.strftime("%A"),
        "current_month": now.strftime("%B"),
        "current_year": now.year,
        "unix_timestamp": int(now.timestamp())
    }


def _is_text_template(template_path: str) -> bool:
    lower_path = template_path.lower()
    return lower_path.endswith(('.md', '.txt', '.markdown'))


def _include_search_paths(template_path: str) -> Tuple[str, ...]:
    """Directories that ``{% include %}`` may read from, most specific first.

    The template's own directory, then the shared library. FileSystemLoader confines lookups to these roots: no ``..``
    leads out.
    """
    paths = [str(Path(template_path).parent)]
    if SHARED_PROMPT_DIR.is_dir():
        shared = str(SHARED_PROMPT_DIR)
        if shared not in paths:
            paths.append(shared)
    return tuple(paths)


@lru_cache(maxsize=64)
def _get_env(search_paths: Tuple[str, ...]) -> PromptSandbox:
    """Jinja environment for a set of include roots.

    Cached: prompts render on every model call. An environment may be used by several threads once it is configured, and
    its loader reloads edited partials. Autoescape is off (markdown, not HTML); an undefined variable renders empty.
    """
    return PromptSandbox(
        loader=_CommentStrippingLoader(list(search_paths), encoding="utf-8"),
        autoescape=False,
    )


def _render_text_template(template_path: str, context: Dict[str, Any]) -> Dict[str, str]:
    """Render a plain text or markdown file as a single system_prompt section.

    ``{% include %}`` resolves against :func:`_include_search_paths`. A template that fails to render goes out as it is,
    with a warning.
    """
    with open(template_path, "r", encoding="utf-8") as f:
        raw_content = strip_prompt_comments(f.read(), template_path)

    try:
        env = _get_env(_include_search_paths(template_path))
        rendered = compiled(env, raw_content).render(**context)
    except Exception as e:
        # A missing include ends here too: the model then reads literal Jinja tags, so the log must say it.
        logger.warning(
            "Failed to render prompt template %s: %s "
            "(includes are resolved from %s; line numbers count without "
            "comment lines) — using unrendered content",
            template_path, e, _include_search_paths(template_path),
        )
        rendered = raw_content

    return {"system_prompt": rendered}


def render_prompts(template_path: str, context: Dict[str, Any], auto_datetime: bool = True, timezone: str = "UTC", location: str = "Unknown") -> Dict[str, str]:
    """Render a prompt file (``.md``, ``.txt``, ``.markdown``) with Jinja into ``{"system_prompt": text}``.

    ``auto_datetime`` adds the current date and time in *timezone* (:func:`get_datetime_context`); they win over *context*.
    Any other file type raises ValueError.
    """
    if auto_datetime:
        datetime_context = get_datetime_context(timezone, location)
        context = {**context, **datetime_context}

    if not _is_text_template(template_path):
        raise ValueError(
            f"Prompt template '{template_path}' is not markdown. YAML prompt "
            f"templates are no longer supported — convert it to a single "
            f"markdown (.md) file (Jinja2 variables still work).")

    logger.debug(f"Rendering markdown prompt template: {template_path}")
    return _render_text_template(template_path, context)
