"""The logs of a process: where they go, what no log may keep, and a console the server never waits on."""
from __future__ import annotations

import atexit
import functools
import logging
import os
import queue
import re
import sys
import sysconfig
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

from concurrent_log_handler import ConcurrentRotatingFileHandler

from .. import own_console
from .redact import mask_url_credentials

# A plugin route whose URL is a key (whoever holds it may use it once) puts the key right after /callback/ or in the
# token parameter of /callback?...; no log keeps it, percent-encoded neither (a URL handed on in a query).
_KEY_IN_PATH = re.compile(
    r"(/plugins/[^/\s?#]+/callback/)[^/\s?#&\"']+"
    r"|(%2Fplugins%2F(?:(?!%2F)[^/\s?#&])+%2Fcallback%2F)(?:(?!%2F)[^/\s?#&\"'])+",
    re.IGNORECASE,
)
# The query of a callback URL, to its end: every token parameter in it is masked, not only the one the route reads. A
# match always takes the whole query, so a line full of callback URLs costs linear time.
_CALLBACK_QUERY = re.compile(
    r"/plugins/[^/\s?#]+/callback/?(?:\?|%3F)[^\s#\"']*"
    r"|%2Fplugins%2F(?:(?!%2F)[^/\s?#&])+%2Fcallback%3F[^\s#&\"']*",
    re.IGNORECASE,
)
_TOKEN_PARAM = re.compile(r"((?:\?|&|%3F|%26)token(?:=|%3D))(?:(?!%26)[^/\s?#&\"'])+", re.IGNORECASE)


def loggable_path(text: str) -> str:
    """``text`` with the key of every callback URL in it masked (``/plugins/<plugin>/callback/***``,
    ``/plugins/<plugin>/callback?token=***``), and every credential in a URL (httpx logs whole URLs at INFO)."""
    if "callback" in text.lower():  # spares a long text the two slow patterns
        text = _CALLBACK_QUERY.sub(lambda query: _TOKEN_PARAM.sub(r"\1***", query.group(0)), text)
        text = _KEY_IN_PATH.sub(lambda found: (found.group(1) or found.group(2)) + "***", text)
    return mask_url_credentials(text)


def _masked(value: Any) -> Any:
    """``value``, or its masked text when that holds a key. A number stays one (%d)."""
    if isinstance(value, (int, float)):
        return value
    try:
        text = str(value)
        shown = loggable_path(text)
    except Exception:  # no text to show: the formatter fails on it the same way and reports it
        return value
    return value if shown == text else shown


_STDLIB = os.path.normcase(sysconfig.get_paths()["stdlib"]) + os.sep


@functools.lru_cache(maxsize=None)
def _library_file(path: str) -> bool:
    """Whether code at ``path`` is a library's: the standard library, any site-packages, or a native module's Rust
    source. By the file and not by the logger's name, as the user's own plugins log under names of their own."""
    path = os.path.normcase(path)
    return (path.startswith(_STDLIB) or path.endswith(".rs")
            or any(part in ("site-packages", "dist-packages") for part in Path(path).parts))


class LibraryDebugFilter(logging.Filter):
    """Drops the DEBUG records of libraries: the MCP client logs every message whole, a screenshot among them, httpcore
    and filelock every step, and together they fill the log. Everything of our own passes."""

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.INFO or not _library_file(record.pathname or "")


class KeyInPathFilter(logging.Filter):
    """Masks callback keys and URL credentials in every record a handler writes.

    Each argument on its own, as uvicorn's access formatter takes the five of them apart. Message and arguments are
    merged only where the key stands in the message itself. A record without a key keeps its very arguments.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "_keys_masked", False):  # one record, several handlers: once is enough
            return True
        record._keys_masked = True
        try:
            args = record.args
            if isinstance(args, Mapping):  # logging's form with one mapping for all
                masked = {name: _masked(value) for name, value in args.items()}
                if any(masked[name] is not args[name] for name in masked):
                    record.args = masked
            elif isinstance(args, tuple) and args:
                masked = tuple(_masked(value) for value in args)
                if any(new is not old for new, old in zip(masked, args)):
                    record.args = masked
            if _masked(record.msg) is not record.msg:
                try:
                    merged = record.getMessage() if record.args else str(record.msg)
                    record.msg, record.args = loggable_path(merged), ()
                except Exception:  # a broken call: its message masked, the handler reports it
                    record.msg = loggable_path(str(record.msg))
            if record.exc_info and not record.exc_text:  # the traceback as the formatter would cache it
                record.exc_text = logging.Formatter().formatException(record.exc_info)
            if record.exc_text:
                record.exc_text = loggable_path(record.exc_text)
        except Exception:  # a broken call is the handler's to report, not the filter's to raise
            pass
        return True


class ColorizedFormatter(logging.Formatter):
    """Colours the level's name, as uvicorn does, and dims the names of our own loggers."""

    COLORS = {
        'TRACE': '\033[34m',     # Blue
        'DEBUG': '\033[36m',     # Cyan  
        'INFO': '\033[32m',      # Green
        'WARNING': '\033[33m',   # Yellow
        'ERROR': '\033[31m',     # Red
        'CRITICAL': '\033[91m',  # Bright Red
        'RESET': '\033[0m',      # Reset
        'BOLD': '\033[1m',       # Bold
        'DIM': '\033[2m',        # Dim
    }
    
    def __init__(self, fmt=None, datefmt=None, style='%', use_colors=None):
        super().__init__(fmt, datefmt, style)
        if use_colors is None:
            self.use_colors = console_colours()
        else:
            self.use_colors = use_colors
    
    def color_level_name(self, level_name: str, level_no: int) -> str:
        if not self.use_colors:
            return level_name
            
        color_map = {
            logging.DEBUG: self.COLORS['DEBUG'],
            logging.INFO: self.COLORS['INFO'], 
            logging.WARNING: self.COLORS['WARNING'],
            logging.ERROR: self.COLORS['ERROR'],
            logging.CRITICAL: self.COLORS['CRITICAL'],
        }
        
        color = color_map.get(level_no, '')
        if color:
            return f"{color}{level_name}{self.COLORS['RESET']}"
        return level_name
    
    def format(self, record):
        # A copy: the other handlers get the same record.
        record_copy = logging.makeLogRecord(record.__dict__)
        
        if self.use_colors:
            record_copy.levelname = self.color_level_name(record.levelname, record.levelno)
            
            if hasattr(record_copy, 'name'):
                if record_copy.name.startswith('agent_system'):
                    record_copy.name = f"{self.COLORS['DIM']}{record.name}{self.COLORS['RESET']}"
        
        return super().format(record_copy)


class SafeUnicodeFormatter(logging.Formatter):
    """For a file or a pipe: a line without colour codes, and without lone surrogates, which UTF-8 cannot write."""

    ANSI_ESCAPE = re.compile(r'\x1b\[[0-9;]*[mG]')

    def format(self, record):
        return self.ANSI_ESCAPE.sub('', super().format(record)).encode('utf-8', 'replace').decode('utf-8')


def console_colours() -> bool:
    """Whether log lines on stdout get colours: a terminal, no NO_COLOR, not a dumb one.

    The TERM check is that of cli_utils.common.dumb_terminal, whose package would import the agent runtime. agent-cli
    sets its console handler again after --color (cli_utils/commands/run.py: colour_console_logs).
    """
    return (stdout_is_terminal() and not os.environ.get("NO_COLOR")
            and os.environ.get("TERM", "").lower() not in ("dumb", "unknown"))


def stdout_is_terminal() -> bool:
    """Whether stdout ends in a terminal: its own, or the launcher's when the API runs on a console of its own
    (own_console) and a pipe passes the output on."""
    try:
        return sys.stdout.isatty() or own_console.output_reaches_a_terminal()
    except Exception:
        return False


def _mask_keys(*targets: logging.Filterer) -> None:
    """No key in a URL leaves through these loggers and handlers."""
    for target in targets:
        if not any(isinstance(f, KeyInPathFilter) for f in target.filters):
            target.addFilter(KeyInPathFilter())


def _drop_handlers(logger: logging.Logger) -> None:
    """Take every handler off. One with a file or a stream of its own is closed; stdout and stderr are shared with
    whoever else writes there (uvicorn, a test's capture)."""
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        if hasattr(handler, "baseFilename") or getattr(handler, "stream", None) not in (None, sys.stdout, sys.stderr):
            try:
                handler.close()
            except Exception:  # a file that does not close must not keep the new log from starting
                pass


def rotating_file_handler(path: "str | Path", formatter: logging.Formatter, *, max_bytes: int = 10 * 1024 * 1024,
                          backup_count: int = 5) -> logging.Handler:
    """A log file that several processes write and that rotates by size, keys in URLs masked.

    Rotated under a file lock: with the stdlib's RotatingFileHandler, a rename that Windows refuses because another
    process has the file open loses the oldest copy. ``utils.log_retention`` finds these files by the handler's class.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    handler = ConcurrentRotatingFileHandler(str(path), maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8",
                                            use_gzip=False)
    handler.setFormatter(formatter)
    _mask_keys(handler)
    return handler


def _console_handler(stream: Any) -> logging.StreamHandler:
    handler = logging.StreamHandler(stream)
    # On a terminal; whether it colours there: console_colours
    handler.setFormatter(ColorizedFormatter("%(asctime)s %(levelname)s %(name)s %(message)s") if stdout_is_terminal()
                         else SafeUnicodeFormatter("%(asctime)s %(levelname)s %(message)s"))
    _mask_keys(handler)
    if hasattr(handler.stream, 'reconfigure'):
        try:
            handler.stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    return handler


def _access_log(level: int, console_handler: logging.Handler) -> None:
    """uvicorn.access goes to the terminal only, never the logfile (a line per request).

    Started as ``uvicorn --factory``, uvicorn gave it a handler of its own before this runs; started through
    uvicorn.run(log_config=None) -- agent-api, the VS Code tasks -- it has none, and uvicorn turns the access log off
    where it finds none: then it gets the console's.
    """
    access_logger = logging.getLogger("uvicorn.access")
    access_logger.setLevel(level)
    access_logger.propagate = False
    for handler in [h for h in access_logger.handlers if getattr(h, "agent_console", False)]:
        access_logger.removeHandler(handler)  # an earlier setup's
    if not access_logger.handlers:
        console_handler.agent_console = True  # type: ignore[attr-defined]
        access_logger.addHandler(console_handler)


def setup_logging(
    enabled: bool,
    level: str, 
    file_path: str,
    rotation_enabled: bool = True,
    max_bytes: int = 10485760,  # 10 MB
    backup_count: int = 5,
    console: Any = None,
    console_level: Optional[int] = None,
) -> Optional[str]:
    """Give the root logger a file handler and a console handler of ``level``, in place of whatever it had.

    The file rotates at ``max_bytes`` (``rotating_file_handler``); without rotation it starts afresh. The console
    is stdout unless ``console`` names a stream, and shows ``console_level`` where that is given. Returns the file's
    path; None when logging is not ``enabled``.
    """
    # On the server's own loggers: started as `uvicorn ... --factory`, uvicorn writes the access log (and a refused
    # WebSocket's path) through handlers of its own, which the root's never see -- also with logging switched off.
    _mask_keys(logging.getLogger("uvicorn.access"), logging.getLogger("uvicorn.error"))
    root = logging.getLogger()
    if not enabled:
        # what an earlier basicConfig left writes on; without any, logging's last resort (WARNING+ to stderr)
        _mask_keys(*root.handlers, *([logging.lastResort] if logging.lastResort else []))
        return None

    # Without it, an older Windows console shows the colour codes as text.
    try:
        if sys.stdout.isatty():
            import colorama
            colorama.init()
    except Exception:
        pass

    lvl = getattr(logging, level.upper(), logging.INFO)
    file_formatter = SafeUnicodeFormatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    if rotation_enabled:
        file_handler = rotating_file_handler(file_path, file_formatter, max_bytes=max_bytes, backup_count=backup_count)
    else:
        os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
        file_handler = logging.FileHandler(file_path, mode="w", encoding="utf-8")
        file_handler.setFormatter(file_formatter)
        _mask_keys(file_handler)
    console_handler = _console_handler(console or sys.stdout)

    _drop_handlers(root)  # not before there are new ones: a log that cannot be opened leaves the old handlers
    root.setLevel(logging.DEBUG)  # everything reaches the handlers, which filter by their levels
    for handler, its_level in ((file_handler, lvl), (console_handler, lvl if console_level is None else console_level)):
        handler.setLevel(its_level)
        handler.filters.insert(0, LibraryDebugFilter())  # first: what it drops need not be searched for keys
        root.addHandler(handler)

    for logger_name in ("uvicorn", "uvicorn.error", "httpcore", "httpx", "asyncio"):
        logger = logging.getLogger(logger_name)
        logger.setLevel(lvl)
        logger.propagate = True  # they have no handlers of their own, the root's write them
    # It warns of every query that asks for more results than there are.
    logging.getLogger("chromadb.segment.impl.vector.local_persistent_hnsw").setLevel(logging.ERROR)
    # At DEBUG it makes a record of every rule it tries on every line, which the handlers drop.
    logging.getLogger("markdown_it").setLevel(logging.INFO)
    _access_log(lvl, console_handler)

    # Every entry point loads the config before it sets logging up: its errors so far are logged now.
    try:
        from ..config.settings import flush_deferred_config_errors
        flush_deferred_config_errors()
    except Exception:  # pragma: no cover - logging must never break the start
        pass

    return file_path


class _ConsoleQueue:
    """What the server's stdout and stderr write, sent on from one thread for both, so that the order stays.

    A console that stops reading (a terminal holding its output) would otherwise hold the event loop in a log line, and
    every run and request with it. While it does not read, up to ``limit`` writes pile up and further ones are dropped;
    once it reads again it is told how many, and why where writing failed. At exit a drained queue gives way to writing
    straight on, for what the last exit handlers say.
    """

    def __init__(self, limit: int = 20000):
        self._queue: queue.Queue = queue.Queue(limit)
        self.dropped, self.failure, self.direct, self._told = 0, "", False, time.monotonic()
        threading.Thread(target=self._drain, name="console-writer", daemon=True).start()
        atexit.register(self.settle)

    def put(self, stream: Any, text: str) -> None:
        try:
            self._queue.put_nowait((stream, text))
        except queue.Full:
            self.dropped += 1

    def _drain(self) -> None:
        while True:
            batch = [self._queue.get()]                     # what is there, up to 1000 at once: a write and
            while len(batch) < 1000:                        # a flush for each line would not keep up
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            runs: list[tuple[Any, list[str]]] = []          # one stream's writes in a row as one
            for stream, text in batch:
                if runs and runs[-1][0] is stream:
                    runs[-1][1].append(text)
                else:
                    runs.append((stream, [text]))
            for stream, texts in runs:
                try:
                    stream.write("".join(texts))
                except Exception:                           # one text the console cannot encode costs
                    for text in texts:                      # only itself: the others one by one
                        self._write(stream, text)
                if self.dropped and (self._queue.empty() or time.monotonic() - self._told > 10):
                    dropped, self._told = self.dropped, time.monotonic()
                    why = self.failure or "the console did not read"
                    if self._write(stream, f"[console] {dropped} outputs dropped ({why});"
                                           f" the log lines are in the log file under logs/\n", lost=0):
                        self.dropped, self.failure = self.dropped - dropped, ""
                try:
                    stream.flush()
                except Exception:
                    pass                                    # a broken console: its next write says so
            for _ in batch:
                self._queue.task_done()

    def _write(self, stream: Any, text: str, lost: int = 1) -> bool:
        try:
            stream.write(text)
            return True
        except Exception as exc:  # a broken console, or text it cannot encode: counted, named
            self.dropped += lost
            self.failure = f"{type(exc).__name__}: {exc}"[:200]
            return False

    def settle(self, wait: float = 1.0) -> None:
        """At exit, wait a moment for the last lines, but not for a console that does not read."""
        deadline = time.monotonic() + wait
        while self._queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.01)
        self.direct = not self._queue.unfinished_tasks


class _UnblockedConsole:
    """A console stream the server never waits on (_ConsoleQueue)."""

    def __init__(self, stream: Any, pending: _ConsoleQueue):
        self._stream, self._pending = stream, pending

    def write(self, text: str) -> int:
        if self._pending.direct:
            return self._stream.write(text)
        self._pending.put(self._stream, text)
        return len(text)

    def flush(self) -> None:
        if self._pending.direct:
            self._stream.flush()

    def __getattr__(self, name: str) -> Any:  # isatty, encoding, fileno, reconfigure: the console's own
        return getattr(self._stream, name)


_unblocked = False
_console_queue: Optional[_ConsoleQueue] = None


def flush_logs(wait: float = 0.5) -> None:
    """Flush logging handlers, the unblocked console queue (if active), and std streams before a forced exit."""
    loggers = [logging.getLogger(), *(lg for lg in list(logging.Logger.manager.loggerDict.values())
                                      if isinstance(lg, logging.Logger))]
    for handler in {h for lg in loggers for h in lg.handlers}:
        try:
            handler.flush()
        except Exception:
            pass
    if _console_queue is not None:
        try:
            _console_queue.settle(wait=wait)
        except Exception:
            pass
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            try:
                stream.flush()
            except (OSError, ValueError):
                pass


def unblock_console() -> None:
    """Send the server's stdout and stderr, and every logging handler that writes to them, through one _ConsoleQueue.

    Uncaught exceptions, a thread's too, and warnings go through logging from then on: the log file has them even where
    the console drops them. Works once per process; call it after setup_logging.
    """
    global _unblocked, _console_queue
    if _unblocked or sys.stdout is None or sys.stderr is None:
        return
    pending = _ConsoleQueue()
    _console_queue = pending
    out, err = _UnblockedConsole(sys.stdout, pending), _UnblockedConsole(sys.stderr, pending)
    streams = {id(sys.stdout): out, id(sys.__stdout__): out, id(sys.stderr): err, id(sys.__stderr__): err}
    loggers = [logging.getLogger(), *(lg for lg in list(logging.Logger.manager.loggerDict.values())
                                      if isinstance(lg, logging.Logger))]
    for handler in {h for lg in loggers for h in lg.handlers}:
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler) \
                and id(handler.stream) in streams:
            handler.setStream(streams[id(handler.stream)])
    sys.stdout, sys.stderr = out, err
    log = logging.getLogger("agent_system.uncaught")

    def uncaught(kind, value, tb):
        if issubclass(kind, KeyboardInterrupt):
            sys.__excepthook__(kind, value, tb)
        else:
            log.critical("Uncaught exception", exc_info=(kind, value, tb))

    def uncaught_in_thread(a):
        if not issubclass(a.exc_type, SystemExit):  # as threading's own: a thread's exit is no crash
            log.critical("Uncaught exception in thread %s", getattr(a.thread, "name", "?"),
                         exc_info=(a.exc_type, a.exc_value, a.exc_traceback))

    if sys.excepthook is sys.__excepthook__:         # a hook somebody else set is left alone
        sys.excepthook = uncaught
    if threading.excepthook is threading.__excepthook__:
        threading.excepthook = uncaught_in_thread
    logging.captureWarnings(True)
    _unblocked = True


def setup_role_logging(logging_config: Any, role: str, **console: Any) -> Optional[str]:
    """setup_logging for one process role ("api", "cli") from the logging config, with its ``console`` arguments.

    The file is the role's ``file_<role>`` setting, else the shared ``file`` with the role in its name (logs/agent.log:
    logs/agent-cli.log), so that the API and a CLI beside it do not write into one.
    """
    path = getattr(logging_config, f"file_{role}", None)
    if not path:
        base = Path(logging_config.file or "logs/agent.log")
        path = str(base.with_name(f"{base.stem or 'agent'}-{role}{''.join(base.suffixes) or '.log'}"))
    written = setup_logging(logging_config.enabled, logging_config.level, path,
                            rotation_enabled=logging_config.rotation_enabled,
                            max_bytes=logging_config.max_bytes,
                            backup_count=logging_config.backup_count,
                            **console)
    days = int(getattr(logging_config, "retention_days", 0) or 0)
    if written and days > 0:
        from .log_retention import keep_logs_within
        try:
            keep_logs_within(days)
        except Exception:  # logging works all the same; the app tries every hour
            logging.getLogger(__name__).warning("log retention failed", exc_info=True)
    return written
